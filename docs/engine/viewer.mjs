// Shared WebGL2 renderer for the gallery, optimizer previews and exported HTML.
// A scene is uploaded once. Camera movement streams only the sorted IDs.
import { FLOATS } from "./layout.mjs"

const vertex = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(location=0) in uint id;
uniform sampler2D splats;
uniform vec4 r0,r1,r2,lens;
uniform vec2 screen;
uniform float shape,pointSize;
uniform int mode;
uniform vec2 extent;
flat out vec4 tint;
flat out vec3 conic;
out vec2 delta;
vec3 rotate(vec4 q,vec3 v) {
  return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}
vec3 heat(float x){
  vec3 a=vec3(.11,.19,.28), b=vec3(.12,.70,.72), c=vec3(1.,.87,.44);
  return mix(mix(a,b,smoothstep(.0,.58,x)),c,smoothstep(.55,1.,x));
}
void main(){
  ivec2 addr=ivec2(int(id&255u)*7,int(id>>8u));
  vec4 pos=texelFetch(splats,addr,0);
  vec4 world=vec4(pos.xyz,1.);
  vec3 p=vec3(dot(world,r0),dot(world,r1),dot(world,r2));
  if(p.z<=.05){gl_Position=vec4(2.,2.,0.,1.);return;}
  vec2 center=lens.zw+lens.xy*p.xy/p.z;
  vec3 scale=exp(texelFetch(splats,addr+ivec2(1,0),0).xyz);
  vec4 q=texelFetch(splats,addr+ivec2(2,0),0);
  vec3 color=texelFetch(splats,addr+ivec2(3,0),0).xyz;
  vec3 dir=(p.x*r0.xyz+p.y*r1.xyz+p.z*r2.xyz)/length(p);
  color+=dir.x*texelFetch(splats,addr+ivec2(4,0),0).xyz
       + dir.y*texelFetch(splats,addr+ivec2(5,0),0).xyz
       + dir.z*texelFetch(splats,addr+ivec2(6,0),0).xyz;
  vec4 invQ=vec4(-q.xyz,q.w);
  vec3 localX=scale*rotate(invQ,lens.x/p.z*(r0.xyz-r2.xyz*(p.x/p.z)));
  vec3 localY=scale*rotate(invQ,lens.y/p.z*(r1.xyz-r2.xyz*(p.y/p.z)));
  float softness=mix(pointSize,.2,shape);
  float a=dot(localX,localX)*shape*shape+softness;
  float b=dot(localX,localY)*shape*shape;
  float c=dot(localY,localY)*shape*shape+softness;
  vec2 corner=vec2((gl_VertexID&1)==0?-1.:1.,(gl_VertexID&2)==0?-1.:1.);
  delta=corner*3.5*sqrt(vec2(a,c));
  gl_Position=vec4((center+delta)/screen*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);
  conic=vec3(c,-b,a)/max(a*c-b*b,.000001);
  float alpha=1./(1.+exp(-pos.w));
  if(mode==1)color=heat(.5+(extent.x-p.z)/(1.8*extent.y));
  if(mode==2)color=abs(rotate(q,scale.x<scale.y&&scale.x<scale.z?vec3(1,0,0):(scale.y<scale.z?vec3(0,1,0):vec3(0,0,1))));
  tint=vec4(clamp(color,0.,1.),mix(.98,alpha,smoothstep(0.,.76,shape)));
}`

const fragment = `#version 300 es
precision highp float;
flat in vec4 tint;
flat in vec3 conic;
in vec2 delta;
out vec4 result;
void main(){
  float r2=dot(delta,delta.x*conic.xy+delta.y*conic.yz);
  if(r2>12.25)discard;
  float a=tint.a*exp(-.5*r2);
  result=vec4(tint.rgb*a,a);
}`

const screenVertex = `#version 300 es
precision highp float;
void main(){
 gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);
}`
const screenFragment = `#version 300 es
precision highp float;
uniform highp sampler2D frame;
out vec4 result;
void main(){result=texelFetch(frame,ivec2(gl_FragCoord.xy),0);}`

function program(gl, vs, fs) {
  const p = gl.createProgram()
  for (const [type, src] of [
    [gl.VERTEX_SHADER, vs],
    [gl.FRAGMENT_SHADER, fs],
  ]) {
    const s = gl.createShader(type)
    gl.shaderSource(s, src)
    gl.compileShader(s)
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s))
    gl.attachShader(p, s)
    gl.deleteShader(s)
  }
  gl.linkProgram(p)
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p))
  return p
}

// Three stable radix passes on positive IEEE-754 depth bits. Starting with
// descending IDs makes ties agree with front-to-back training order.
export class Sorter {
  constructor(n) {
    this.a = new Uint32Array(n)
    this.b = new Uint32Array(n)
    this.depth = new Float32Array(n)
    this.bits = new Uint32Array(this.depth.buffer)
    this.count = new Uint32Array(2048)
  }
  order(raw, forward) {
    const { a, b, bits, count, depth } = this
    const n = a.length
    for (let i = 0, k = 0; i < n; i++, k += FLOATS) {
      a[i] = n - 1 - i
      depth[i] = Math.max(
        0,
        raw[k] * forward[0] + raw[k + 1] * forward[1] + raw[k + 2] * forward[2] + forward[3],
      )
    }
    for (let pass = 0; pass < 3; pass++) {
      const shift = pass * 11,
        src = pass === 1 ? b : a,
        dst = pass === 1 ? a : b
      count.fill(0)
      for (let i = 0; i < n; i++) count[(bits[i] >>> shift) & 2047]++
      let p = 0
      for (let j = count.length - 1; j >= 0; j--) {
        const len = count[j]
        count[j] = p
        p += len
      }
      for (let i = 0; i < n; i++) {
        const j = src[i]
        dst[count[(bits[j] >>> shift) & 2047]++] = j
      }
    }
    return b
  }
}

function texture(gl) {
  const t = gl.createTexture()
  gl.bindTexture(gl.TEXTURE_2D, t)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
  return t
}
export class Viewer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      premultipliedAlpha: true,
      alpha: true,
      depth: false,
      preserveDrawingBuffer: true,
    })
    if (!gl)
      throw new Error("WebGL 2 is unavailable. Enable hardware acceleration or try another browser.")
    this.gl = gl
    this.canvas = canvas
    this.p = program(gl, vertex, fragment)
    this.uniform = Object.fromEntries(
      "r0 r1 r2 lens screen shape pointSize mode extent"
        .split(" ")
        .map((name) => [name, gl.getUniformLocation(this.p, name)]),
    )
    this.data = texture(gl)
    this.va = gl.createVertexArray()
    gl.bindVertexArray(this.va)
    this.index = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, this.index)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 4, 0)
    gl.vertexAttribDivisor(0, 1)
    gl.bindVertexArray(null)
    // A half-float target can accumulate visible rounding error through long
    // runs of translucent layers. Float32 blending is a separate extension.
    const color = gl.getExtension("EXT_color_buffer_float")
    this.full = Boolean(color && gl.getExtension("EXT_float_blend"))
    if (color || gl.getExtension("EXT_color_buffer_half_float")) {
      this.blit = program(gl, screenVertex, screenFragment)
      this.high = texture(gl)
      this.fbo = gl.createFramebuffer()
    }
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    gl.disable(gl.DEPTH_TEST)
  }
  setModel(raw) {
    const gl = this.gl
    const n = raw.length / FLOATS
    if (!Number.isInteger(n) || !n || n > 65535) throw new Error("Invalid model length")
    this.raw = raw
    this.count = n
    this.sorter = new Sorter(n)
    const rows = Math.ceil(n / 256)
    const packed = new Float32Array(256 * rows * FLOATS)
    packed.set(raw)
    gl.bindTexture(gl.TEXTURE_2D, this.data)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 7 * 256, rows, 0, gl.RGBA, gl.FLOAT, packed)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.index)
    gl.bufferData(gl.ARRAY_BUFFER, n * 4, gl.DYNAMIC_DRAW)
  }
  resize(w, h) {
    const gl = this.gl
    if (w === this.w && h === this.h) return
    this.canvas.width = this.w = w
    this.canvas.height = this.h = h
    gl.viewport(0, 0, w, h)
    if (this.fbo) {
      gl.bindTexture(gl.TEXTURE_2D, this.high)
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        this.full ? gl.RGBA32F : gl.RGBA16F,
        w,
        h,
        0,
        gl.RGBA,
        this.full ? gl.FLOAT : gl.HALF_FLOAT,
        null,
      )
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo)
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.high, 0)
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        gl.deleteFramebuffer(this.fbo)
        this.fbo = null
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    }
  }
  draw({ view, lens }, { shape = 1, mode = 0, distance = 4, radius = 1, pointSize = 0.35 } = {}) {
    const gl = this.gl,
      u = this.uniform
    if (!this.raw || !this.w) return
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo ?? null)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.enable(gl.BLEND)
    gl.useProgram(this.p)
    gl.bindVertexArray(this.va)
    gl.bindTexture(gl.TEXTURE_2D, this.data)
    gl.bindBuffer(gl.ARRAY_BUFFER, this.index)
    const z = view.slice(8, 12)
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.sorter.order(this.raw, z))
    gl.uniform4fv(u.r0, view.slice(0, 4))
    gl.uniform4fv(u.r1, view.slice(4, 8))
    gl.uniform4fv(u.r2, z)
    gl.uniform4fv(u.lens, lens)
    gl.uniform2f(u.screen, this.w, this.h)
    gl.uniform1f(u.shape, shape)
    gl.uniform1f(u.pointSize, pointSize)
    gl.uniform1i(u.mode, mode)
    gl.uniform2f(u.extent, distance, radius)
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count)
    gl.bindVertexArray(null)
    if (this.fbo) {
      gl.disable(gl.BLEND)
      gl.bindFramebuffer(gl.FRAMEBUFFER, null)
      gl.useProgram(this.blit)
      gl.bindTexture(gl.TEXTURE_2D, this.high)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
  }
  destroy() {
    const gl = this.gl
    gl.deleteTexture(this.data)
    gl.deleteBuffer(this.index)
    gl.deleteVertexArray(this.va)
    gl.deleteProgram(this.p)
    if (this.high) {
      gl.deleteTexture(this.high)
      gl.deleteProgram(this.blit)
    }
    if (this.fbo) gl.deleteFramebuffer(this.fbo)
  }
}
