// Differentiable rasterization. Model space is Y-up, camera space is OpenCV.
// Colors and opacities are independent. Pixel colors are premultiplied.
// All host and storage arrays have a stride divisible by 16 bytes.
struct Frame {
  right: vec4f,
  down: vec4f,
  forward: vec4f,
  lens: vec4f,        // fx fy cx cy
  dims: vec4u,        // width, height, count, target offset in pixels
  options: vec4u,     // differentiate, update, squared loss, model flags
  rates: vec4f,       // position, opacity logit, log scales, rotation tangent
  params: vec4f,      // rgb rate, 1/(1-beta1^step), 1/(1-beta2^step), loss epsilon
}
struct Splat {
  pos: vec4f,         // world position and opacity logit
  shape: vec4f,       // log standard deviations
  q: vec4f,           // unit quaternion, xyzw
  rgb: vec4f,
  hx: vec4f,          // RGB coefficient of the unit ray's world X component
  hy: vec4f,
  hz: vec4f,
}
struct Moments { m: Splat, v: Splat }
struct Screen {
  center: vec4f,      // pixel x,y, camera depth, opacity
  conic: vec4f,       // inverse covariance xx xy yy
  color: vec4f,
}
struct Grad {
  lanes: array<atomic<i32>,12>,
}
struct Record {
  last: Splat,
  importance: vec4f,  // integrated mass, error, center gradient, visible views
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage,read_write> model: array<Splat>;
@group(0) @binding(2) var<storage,read_write> moments: array<Moments>;
@group(0) @binding(3) var<storage,read_write> projected: array<Screen>;
@group(0) @binding(4) var<storage,read_write> bins: array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> gradient: array<Grad>;
@group(0) @binding(6) var<storage,read> photos: array<u32>;
@group(0) @binding(7) var<storage,read_write> image: array<vec4f>;
@group(0) @binding(8) var<storage,read_write> records: array<Record>;

const CAP = 2048u;
const TILE = 8u;
const PREBLUR = 0.20;
const CUTOFF = 6.125; // 3.5 standard deviations

fn rotate(q:vec4f, v:vec3f) -> vec3f {
  return v + 2.0*cross(q.xyz, cross(q.xyz,v) + q.w*v);
}

fn axes(s:Splat) -> mat3x3f {
  let d=exp(s.shape.xyz);
  return mat3x3f(rotate(s.q,vec3f(d.x,0,0)),
                 rotate(s.q,vec3f(0,d.y,0)),
                 rotate(s.q,vec3f(0,0,d.z)));
}

fn view(p:vec3f) -> vec3f {
  let x=vec4f(p,1);
  return vec3f(dot(frame.right,x),dot(frame.down,x),dot(frame.forward,x));
}

fn ray(p:vec3f) -> vec3f {
  return (p.x*frame.right.xyz+p.y*frame.down.xyz+p.z*frame.forward.xyz)/length(p);
}

fn appearance(g:Splat,dir:vec3f) -> vec3f {
  return g.rgb.xyz + dir.x*g.hx.xyz + dir.y*g.hy.xyz + dir.z*g.hz.xyz;
}

fn jacobian(p:vec3f) -> mat2x3f {
  let f=frame.lens.xy/p.z;
  return mat2x3f(f.x*(frame.right.xyz-frame.forward.xyz*(p.x/p.z)),
                 f.y*(frame.down.xyz-frame.forward.xyz*(p.y/p.z)));
}

// Exact support test for an axis-aligned pixel box. If the center is
// outside the box, the minimum of the quadratic lies on one of the two
// faces nearest the center. Minimize over the other axis, then clamp.
fn overlaps(tile:vec2u, mu:vec2f, q:vec3f) -> bool {
  let low=vec2f(tile*TILE)+0.5-mu;
  let high=low+7.;
  let p=clamp(vec2f(0.),low,high);
  let y=clamp(-q.y*p.x/q.z,low.y,high.y);
  let x=clamp(-q.y*p.y/q.x,low.x,high.x);
  let xx=vec2f(p.x,x);
  let yy=vec2f(y,p.y);
  return any(q.x*xx*xx+2.*q.y*xx*yy+q.z*yy*yy<=vec2f(2.*CUTOFF+.001));
}

fn capacity(total:u32) -> u32 {
  return (arrayLength(&bins)-1u)/total-1u;
}

// Append only to overlapping tiles. Count overflow instead of racing past a buffer.
// Index zero is a sticky diagnostic across an entire submitted batch.
@compute @workgroup_size(128)
fn project(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if (i>=frame.dims.z) {return;}
  let g=model[i];
  let p=view(g.pos.xyz);
  projected[i].center=vec4f(0);
  if (p.z<=0.05) {return;}
  let mu=frame.lens.zw + frame.lens.xy*p.xy/p.z;
  let local=transpose(axes(g))*jacobian(p);
  let a=dot(local[0],local[0])+PREBLUR;
  let b=dot(local[0],local[1]);
  let c=dot(local[1],local[1])+PREBLUR;
  let det=max(a*c-b*b,0.000001);
  let sigma=vec2f(sqrt(a),sqrt(c));
  let grid=frame.dims.xy/TILE;
  let lo=vec2u(clamp(floor((mu-3.5*sigma)/8.0),vec2f(0),vec2f(grid)));
  let hi=vec2u(clamp(ceil((mu+3.5*sigma)/8.0),vec2f(0),vec2f(grid)));
  if (any(hi<=lo)) {return;}
  let opacity=1.0/(1.0+exp(-g.pos.w));
  // A narrow footprint needs high precision for subpixel gradient sums.
  // Bound support with the inclusive pixel box and leave room for the
  // largest per-channel derivative of a 0.2-pixel² prefiltered Gaussian.
  let spans=min(ceil(7.0*sigma)+1.0,vec2f(frame.dims.xy));
  let fixed=min(4194304.,150000000./(spans.x*spans.y));
  projected[i]=Screen(vec4f(mu,p.z,opacity),vec4f(vec3f(c,-b,a)/det,fixed),vec4f(clamp(appearance(g,ray(p)),vec3f(0.),vec3f(1.)),1));
  for(var y=lo.y;y<hi.y;y++){
    for(var x=lo.x;x<hi.x;x++){
      if !overlaps(vec2u(x,y),mu,vec3f(c,-b,a)/det) {continue;}
      let tile=y*grid.x+x;
      let cap=capacity(grid.x*grid.y);
      let index=atomicAdd(&bins[1u+tile],1u);
      if(index<cap){
        atomicStore(&bins[1u+grid.x*grid.y+tile*cap+index],i);
      }else{
        atomicAdd(&bins[0],1u);
      }
    }
  }
}

// Local sort, using the full positive-float depth bits and the splat ID
// as a deterministic tie breaker. Pad only to the next power of two.
var<workgroup> order: array<vec2u,CAP>;


fn gather(tile:u32, lane:u32, total:u32) -> u32 {
  if lane==0u {
    order[0]=vec2u(min(capacity(total),atomicLoad(&bins[tile+1u])));
  }
  let n=workgroupUniformLoad(&order[0]).x;
  let size=1u<<(32u-countLeadingZeros(max(n,1u)-1u));
  for(var k=lane;k<size;k+=64u){
    var key=vec2u(0xffffffffu);
    if k<n {
      let j=atomicLoad(&bins[1u+total+tile*capacity(total)+k]);
      key=vec2u(bitcast<u32>(projected[j].center.z),j);
    }
    order[k]=key;
  }
  workgroupBarrier();
  for(var width=2u;width<=size;width*=2u) {
    for(var halfwidth=width/2u;halfwidth>0u;halfwidth/=2u) {
      for(var t=lane;t<size/2u;t+=64u){
        let p=t+(t&(~(halfwidth-1u)));
        let a=order[p];
        let b=order[p+halfwidth];
        let le=a.x<b.x || (a.x==b.x && a.y<b.y);
        if (le!=((p&width)==0u)) {
          order[p]=b;
          order[p+halfwidth]=a;
        }
      }
      workgroupBarrier();
    }
  }
  return n;
}

fn weight(g:Screen,pixel:vec2f) -> vec3f {
  let dx=pixel-g.center.xy;
  let v=g.conic.xy*dx.x+g.conic.yz*dx.y;
  let r2=0.5*dot(dx,v);
  return vec3f(v,select(0.,g.center.w*exp(-r2),r2<=CUTOFF));
}

fn accumulate(j:u32, k:u32, x:f32) {
  atomicAdd(&gradient[j].lanes[k],i32(round(projected[j].conic.w*x)));
}

// One workgroup per 8x8 tile. The adjoint replays the blend in forward order.
// Its suffix is recoverable from the final color, prefix and transmittance.
// This costs no per-pixel tape and no global list of pixel/splat intersections.
@compute @workgroup_size(8,8)
fn raster(@builtin(workgroup_id) group:vec3u,
          @builtin(local_invocation_index) lane:u32,
          @builtin(global_invocation_id) gid:vec3u) {
  let grid=frame.dims.xy/TILE;
  let n=gather(group.y*grid.x+group.x,lane,grid.x*grid.y);
  let pixel=vec2f(gid.xy)+0.5;
  let index=gid.y*frame.dims.x+gid.x;
  var rgba=vec4f(0);
  var T=1.0;
  var end=0u;
  for(;end<n && T>0.0001;end++){
    let g=projected[order[end].y];
    let alpha=weight(g,pixel).z;
    rgba+=g.color*(T*alpha);
    T*=1.-alpha;
  }
  image[index]=rgba;
  if (frame.options.x==0u || end==0u) {return;}
  let photo=unpack4x8unorm(photos[frame.dims.w+index]);
  let delta=rgba-vec4f(photo.rgb*photo.a,photo.a);
  let eps=frame.params.w;
  var d=delta*inverseSqrt(delta*delta+vec4f(eps*eps))*vec4f(.33333333,.33333333,.33333333,.48);
  if frame.options.z>0u {d=delta;}
  let residual=dot(abs(delta),vec4f(.33333333,.33333333,.33333333,.48));
  var suffix=rgba;
  T=1.0;
  for(var k=0u;k<end;k++){
    let j=order[k].y;
    let g=projected[j];
    let value=weight(g,pixel);
    let alpha=value.z;
    if alpha<=0.0 {continue;}
    let coeff=T*alpha;
    suffix-=coeff*g.color;
    let factor=alpha*dot(d,T*g.color - suffix/(1.-alpha));
    let v=value.xy;
    accumulate(j,0u,factor*v.x);
    accumulate(j,1u,factor*v.y);
    accumulate(j,2u,factor*(1.-g.center.w));
    accumulate(j,3u,0.5*factor*v.x*v.x);
    accumulate(j,4u,factor*v.x*v.y);
    accumulate(j,5u,0.5*factor*v.y*v.y);
    accumulate(j,6u,coeff*d.x);
    accumulate(j,7u,coeff*d.y);
    accumulate(j,8u,coeff*d.z);
    accumulate(j,9u,coeff);
    accumulate(j,10u,coeff*residual);
    T*=1.-alpha;
  }
}

// A rotation update is a world-space tangent vector. Keeping the optimizer
// in three tangent coordinates avoids unconstrained quaternion drift.
fn tangent(q:vec4f, omega:vec3f) -> vec4f {
  let delta=vec4f(omega*q.w+cross(omega,q.xyz),-dot(omega,q.xyz));
  return normalize(q+0.5*delta);
}

fn take(i:u32, k:u32) -> f32 {
  return f32(atomicExchange(&gradient[i].lanes[k],0i))/max(projected[i].conic.w,1.);
}

fn adam(g:vec4f, m:ptr<function, vec4f>, v:ptr<function, vec4f>) -> vec4f {
  *m=0.9*(*m)+0.1*g;
  *v=0.999*(*v)+0.001*g*g;
  return ((*m)*frame.params.y)/(sqrt((*v)*frame.params.z)+vec4f(0.000001));
}

@compute @workgroup_size(128)
fn step(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if i>=frame.dims.z {return;}
  var g=model[i];
  let uv=vec2f(take(i,0u),take(i,1u));
  let opacity=take(i,2u);
  let cov=vec3f(take(i,3u),take(i,4u),take(i,5u));
  var rgb=vec4f(take(i,6u),take(i,7u),take(i,8u),0.);
  let mass=take(i,9u);
  let err=take(i,10u);
  var mean=vec3f(0);
  var scales=vec3f(0);
  var torque=vec3f(0);
  var dir=vec3f(0);
  let directional=(frame.options.w & 2u)!=0u;
  if projected[i].center.z>0.0 {
    let p=view(g.pos.xyz);
    let J=jacobian(p);
    let E=axes(g);
    let local=transpose(E)*J;
    let a=local[0];
    let b=local[1];
    let da=2.*cov.x*a+cov.y*b;
    let db=2.*cov.z*b+cov.y*a;
    let du=E*da;
    let dv=E*db;
    let rz=frame.forward.xyz;
    let dz=dot(du,J[0])+dot(dv,J[1]);
    // Includes the derivative of the perspective Jacobian, not only
    // the shift in the projected mean.
    mean=J*uv-(J[0]*dot(du,rz)+J[1]*dot(dv,rz)+rz*dz)/p.z;
    scales=da*a+db*b;
    torque=cross(du,J[0])+cross(dv,J[1]);
    if directional {
      dir=ray(p);
      let color=appearance(g,dir);
      var deriv=select(rgb.xyz,vec3f(0.),color<vec3f(0.));
      deriv=select(deriv,vec3f(0.),color>vec3f(1.));
      rgb=vec4f(deriv,0.);
      let gd=vec3f(dot(rgb,g.hx),dot(rgb,g.hy),dot(rgb,g.hz));
      mean+=(gd-dot(gd,dir)*dir)/length(p);
    }
    if (frame.options.w & 1u)!=0u {
      scales=vec3f(dot(scales,vec3f(1.)));
      torque=vec3f(0.);
    }
  }
  let d=Splat(vec4f(mean,opacity),vec4f(scales,0),vec4f(torque,0),rgb,dir.x*rgb,dir.y*rgb,dir.z*rgb);
  records[i].last=d;
  records[i].importance+=vec4f(mass,err,length(uv),select(0.,1.,mass>0.01));
  if frame.options.y==0u {return;}
  var m=moments[i].m;
  var v=moments[i].v;
  g.pos-=vec4f(vec3f(frame.rates.x),frame.rates.y)*adam(d.pos,&m.pos,&v.pos);
  g.pos.w=clamp(g.pos.w,-7.0,5.0);
  let logs=g.shape-frame.rates.z*adam(d.shape,&m.shape,&v.shape);
  g.shape=vec4f(clamp(logs.xyz,vec3f(-7.6),vec3f(-2.35)),0);
  g.q=tangent(g.q,-frame.rates.w*adam(d.q,&m.q,&v.q).xyz);
  g.rgb=clamp(g.rgb-frame.params.x*adam(d.rgb,&m.rgb,&v.rgb),vec4f(0.),vec4f(1.));
  if directional {
    let rate=frame.params.x*.43;
    let reg=.035*mass;
    g.hx=clamp(g.hx-rate*adam(d.hx+reg*g.hx,&m.hx,&v.hx),vec4f(-.5),vec4f(.5));
    g.hy=clamp(g.hy-rate*adam(d.hy+reg*g.hy,&m.hy,&v.hy),vec4f(-.5),vec4f(.5));
    g.hz=clamp(g.hz-rate*adam(d.hz+reg*g.hz,&m.hz,&v.hz),vec4f(-.5),vec4f(.5));
  }
  model[i]=g;
  moments[i]=Moments(m,v);
}
