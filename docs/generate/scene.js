// Visualization only. The observing direction and the scientific waveforms
// are independent of the camera, drawing scale and playback clock.
export function binaryScene(canvas, compact, invalidate, preferWebGL = true) {
  const { sin, cos, sqrt, PI, hypot, exp, abs, min, max } = Math;
  const tau = PI * 2,
    shells = 144,
    extent = 8.8,
    points = 100;
  const modes = new Float32Array(shells * 2);
  const ribbon = new Float32Array((points + 1) * 6);
  const clamp = (x, l = 0, h = 1) => max(l, min(x, h));
  function smooth(a, b, x) {
    const u = clamp((x - a) / (b - a));
    return u * u * (3 - 2 * u);
  }
  const defaultPitch = 0.57;
  let yaw = 0,
    pitch = defaultPitch,
    drag,
    renderer;
  function reset() {
    yaw = 0;
    pitch = defaultPitch;
    invalidate();
  }
  canvas.onpointerdown = (e) => {
    if (!e.isPrimary) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, yaw, pitch };
  };
  canvas.onpointermove = (e) => {
    if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
    yaw = drag.yaw + (5 * (e.clientX - drag.x)) / canvas.clientWidth;
    pitch = clamp(drag.pitch - (2.55 * (e.clientY - drag.y)) / canvas.clientHeight, 0.08, 1.49);
    invalidate();
  };
  canvas.onlostpointercapture = () => {
    drag = null;
  };
  canvas.ondblclick = reset;
  const observer = new ResizeObserver(invalidate);
  observer.observe(canvas);

  // One ephemeris drives both bodies, the past paths and the retarded field.
  function motion(p, peak) {
    const bns = p.source === 'BNS',
      mixed = p.source === 'NSBH';
    const share = 1 / (1 + p.q),
      arms = [-share, 1 - share];
    const cone = min(0.39, 0.55 * max(hypot(p.s1x, p.s1y), hypot(p.s2x, p.s2y) / p.q));
    const base = 3.26,
      stop = bns ? 1.19 : 1.36;
    const transition = peak * 0.952;
    const reduction = 1 - (stop / base) ** 4;
    const omega0 = compact ? tau / 4.65 : (tau * 4.1) / transition;
    const factor = compact ? 0 : (omega0 * transition * 8) / (5 * reduction);
    const omegaEnd = omega0 * (base / stop) ** 1.5;
    const t1 = compact ? 0 : factor * (1 - (stop / base) ** 2.5);
    const delay = compact ? 1.6 : 1.045;
    function state(t) {
      // Adiabatic chirp followed by a short illustrative plunge in the explorer.
      const u = compact ? 0 : min(1, t / transition);
      const age = compact ? 0 : max(0, t - transition);
      const frac = compact ? 0 : clamp(age / (peak - transition));
      const a0 = base * (1 - reduction * u) ** 0.25;
      const a = a0 * (1 - (bns ? 0.015 : 1) * smooth(0, 1, frac));
      const phase = compact
        ? omega0 * t
        : age > 0
          ? t1 + omegaEnd * age
          : factor * (1 - (1 - reduction * u) ** 0.625);
      const e = p.e * min(1, a0 / base) ** (19 / 12) * (1 - smooth(0.72, 1, u));
      // The initial radial anomaly is pi. Point the initial separation to the right.
      const mean = PI + (phase % tau);
      let E = mean;
      for (let j = 0; j < 4; j++) E -= (E - e * sin(E) - mean) / (1 - e * cos(E));
      const C = cos(E),
        S = sin(E),
        B = sqrt(1 - e * e),
        D = 1 - e * C;
      const X = (e - C) / D,
        Y = (-B * S) / D,
        VX = S / D,
        VY = (-B * C) / D;
      const alpha = -0.67 + 0.185 * (compact ? phase : min(phase, t1));
      const ca = cos(alpha),
        sa = sin(alpha),
        cb = cos(cone),
        sb = sin(cone);
      const xx = 1 - (1 - cb) * sa * sa,
        xy = (1 - cb) * ca * sa,
        yy = 1 - (1 - cb) * ca * ca;
      const x = xx * X + xy * Y,
        y = xy * X + yy * Y,
        z = (ca * Y - sa * X) * sb;
      const vx = xx * VX + xy * VY,
        vy = xy * VX + yy * VY;
      // Trace-free planar quadrupole, including the eccentric radial velocity.
      const envelope = (compact ? 1 : min(1.38, base / a0)) * exp(-max(0, t - peak) * 3.75);
      const r = a * D;
      return {
        x: x * r,
        y: y * r,
        z: z * r,
        r,
        phase,
        plus: 0.5 * envelope * ((x * x - y * y) / D - vx * vx + vy * vy),
        cross: envelope * ((x * y) / D - vx * vy),
      };
    }
    return { bns, mixed, share, arms, cone, delay, state, base, omega0 };
  }

  function render(p, time, peak = Infinity) {
    const width = canvas.clientWidth,
      height = canvas.clientHeight;
    if (!width || !height) return;
    const pixel = min(devicePixelRatio || 1, 2, 1350 / width);
    const w = Math.round(width * pixel),
      h = Math.round(height * pixel);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const { bns, mixed, share, arms, cone, delay, state, base, omega0 } = motion(p, peak);
    const current = state(time);
    const x0 = width * (compact ? 0.58 : 0.51),
      y0 = height * (compact ? 0.485 : 0.47);
    const view = yaw - 0.145,
      cy = cos(view),
      sy = sin(view),
      sp = sin(pitch),
      cp = cos(pitch);
    const roll = -0.14,
      cr = cos(roll),
      sr = sin(roll);
    const soft = compact ? 1 : 1 - smooth(peak - 0.31, peak - 0.075, time);
    const join = bns ? 0 : 1 - soft;
    const ratio = Math.pow(p.q, 0.37);
    const sizes = bns ? [0.685, 0.675] : mixed ? [0.875, 0.59] : [0.854, 0.854 / ratio];
    // Fixed barycentric framing prevents the grid from following the lighter star.
    const outer = base * (1 + p.e) * (1 - share);
    const reach = max(outer + sizes[1], base * share * (1 + p.e) + sizes[0]);
    const vertical = outer * min(1, sin(min(PI / 2, pitch + cone)) + 0.094) + sizes[1];
    const scale = min(
      width / (compact ? 12.7 : 13.35),
      height / 6.45,
      (height * 0.438) / vertical,
      (width * (compact ? 0.338 : 0.423)) / reach,
    );
    function project(x, y, z) {
      const a = cy * x - sy * y,
        b = sy * x + cy * y,
        v = b * sp - z * cp,
        depth = b * cp + z * sp;
      const f = scale / (1 - depth / 28);
      return { x: x0 + f * (a * cr - v * sr), y: y0 + f * (a * sr + v * cr), depth, f };
    }
    const bodies = arms.map((arm, i) => {
      const loc = project(current.x * arm, current.y * arm, current.z * arm);
      const star = bns || (mixed && i === 1);
      const L = i ? p.lambda2 : p.lambda1;
      const tide = star ? min(0.235, ((0.041 * L) / 600) * (base / max(1, current.r)) ** 3) : 0;
      return { ...loc, star, i, tide, r: sizes[i] * loc.f * (1 - 0.45 * join), opacity: 1 - join };
    });
    const angle = Math.atan2(bodies[1].y - bodies[0].y, bodies[1].x - bodies[0].x);
    if (join > 0) {
      const remnant = project(0, 0, 0);
      bodies.push({
        ...remnant,
        star: false,
        r: scale * (0.94 + share * 0.5) * (0.65 + 0.35 * join),
        i: 0,
        opacity: join,
        tide: 0.09 * cos(omega0 * 13 * (time - peak)) * exp(-max(time - peak, 0) * 4),
      });
    }
    for (let i = 0; i < shells; i++) {
      const wave = state(time - (delay * extent * i) / (shells - 1));
      modes[2 * i] = wave.plus;
      modes[2 * i + 1] = wave.cross;
    }
    const half = 4 * share * (1 - share);
    const duration = compact ? tau / omega0 : (tau / omega0) * max(0.25, min(1, current.r / base) ** 1.5);
    for (let j = 0; j <= points; j++) {
      const past = state(time - (0.82 * duration * j) / points);
      for (let i = 0; i < 2; i++) {
        const projected = project(arms[i] * past.x, arms[i] * past.y, arms[i] * past.z);
        const k = 3 * (i * (points + 1) + j);
        ribbon[k] = projected.x;
        ribbon[k + 1] = projected.y;
        ribbon[k + 2] = j / points;
      }
    }
    const frame = {
      w,
      h,
      width,
      height,
      pixel,
      scale,
      x0,
      y0,
      view,
      pitch,
      roll,
      time,
      angle,
      arms,
      share,
      strength: 0.65 + 0.35 * half,
      current,
      bodies,
      project,
      join,
      bns,
      mixed,
    };
    renderer(frame);
  }
  function shaderRenderer(gl) {
    const common = `#version 300 es
precision highp float;
uniform vec2 viewport;
uniform float clock;
`;
    function compile(kind, text) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, common + text);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      return shader;
    }
    function program(vertex, fragment) {
      const p = gl.createProgram();
      gl.attachShader(p, compile(gl.VERTEX_SHADER, vertex));
      gl.attachShader(p, compile(gl.FRAGMENT_SHADER, 'out vec4 color;\n' + fragment));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
      const uniform = {};
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
        const name = gl.getActiveUniform(p, i).name;
        uniform[name.split('[')[0]] = gl.getUniformLocation(p, name);
      }
      return ({ width, height, time }) => {
        gl.useProgram(p);
        gl.uniform2f(uniform.viewport, width, height);
        gl.uniform1f(uniform.clock, time);
        return uniform;
      };
    }
    const rect = `
      vec2 corners(){
        return vec2(gl_VertexID & 1,gl_VertexID >> 1)*2.-1.;
      }
      vec4 screen(vec2 p){
        return vec4((p/viewport*2.-1.)*vec2(1.,-1.),0.,1.);
      }
    `;
    const sky = program(
      rect +
        `
      out vec2 point;
      void main(){
        point=viewport*.5*(corners()+1.);
        gl_Position=screen(point);
      }`,
      `
      in vec2 point;
      uniform vec2 center;
      vec2 random(vec2 p){
        vec3 h=fract(p.xyx*vec3(.1031,.1030,.0973));
        h+=dot(h,h.yzx+33.33);return fract((h.xx+h.yz)*h.zy);
      }
      float stars(float count,float key){
        vec2 p=point/count+key,r=random(floor(p));
        float d=length((fract(p)-.12-.76*r)*count);
        float s=pow(r.y,5.);
        return (.28+.72*s)*(1.-smoothstep(.06,.65+.76*s,d))+.35*s*exp(-.85*d);
      }
      void main(){
        vec2 v=(point-center)/viewport*vec2(1.45,1.);
        float veil=exp(-dot(v,v)*7.);
        float dots=.27*stars(19.,4.)+.78*stars(53.,9.)+.41*stars(30.,3.);
        color=vec4(veil*vec3(.018,.105,.245)+dots*vec3(.72,.87,1.),max(.25*veil,dots));
      }`,
    );
    const field = program(
      rect +
        `
      layout(location=0) in vec2 xy;
      uniform vec2 center, separation, arms;
      uniform vec3 camera;
      uniform float scale, strength;
      uniform vec2 modes[${shells}];
      out vec2 uv;
      out float signal, amplitude;
      out float nearCore;
      vec2 turn(vec2 v,float a){return vec2(v.x*cos(a)-v.y*sin(a),v.y*cos(a)+v.x*sin(a));}
      void main(){
        float r=length(xy);
        float k=min(r/${extent.toFixed(1)},1.)*${(shells - 1).toFixed(1)};
        int i=min(int(k),${shells - 2});
        vec2 Q=mix(modes[i],modes[i+1],k-float(i));
        vec2 normal=vec2(xy.x*xy.x-xy.y*xy.y,2.*xy.x*xy.y)/max(.0001,r*r);
        float mag=length(Q);
        signal=dot(Q,normal)/max(.001,mag);
        amplitude=min(1.17,mag)*strength;
        float r1=length(xy-arms.x*separation);
        float r2=length(xy-arms.y*separation);
        nearCore=min(r1,r2);
        float well=arms.y*inversesqrt(.29+r1*r1)-arms.x*inversesqrt(.23+r2*r2);
        float slope=length(modes[i+1]-modes[i])*16.;
        float displacement=signal*amplitude*smoothstep(1.12,2.51,r)*min(1.,3.7/max(1.,slope));
        float z=-.055-.84*well+.145*displacement/(1.+.10*r);
        vec2 v=turn(xy,camera.x);
        float depth=v.y*cos(camera.y)+z*sin(camera.y);
        vec2 pos=turn(vec2(v.x,v.y*sin(camera.y)-z*cos(camera.y)),camera.z);
        gl_Position=screen(center+pos*scale/(1.-depth/28.));
        uv=xy;
      }`,
      `
      in vec2 uv;
      in float signal,nearCore,amplitude;
      uniform float strength;
      void main(){
        float r=length(uv);
        vec2 q=uv*2.47;
        vec2 aa=max(fwidth(q),vec2(.00005));
        vec2 line=abs(fract(q+.5)-.5)/aa;
        float grid=1.-smoothstep(.02,1.07,min(line.x,line.y));
        float fade=(1.-smoothstep(3.72,8.73,r))*smoothstep(.16,.68,nearCore);
        float gas=exp(-max(0.,nearCore-.34)*2.1);
        float far=smoothstep(1.14,2.52,r);
        float phase=.5+.5*clamp(signal,-1.,1.);
        float wave=amplitude*far*min(1.,4.4/(r+.1));
        float crest=pow(phase,8.)*wave;
        float fine=pow(phase,42.)*wave;
        float wire=grid*(.163+.114*phase*wave+.41*gas+.2*crest);
        float light=.023+.13*gas+.032*phase*wave+.17*crest+.26*fine;
        vec3 blue=vec3(.13,.50,1.);
        vec3 result=light*blue+fine*vec3(.04,.085,.08)+wire*vec3(.23,.65,1.);
        color=vec4(fade*result,0.);
      }`,
    );
    const path = program(
      rect +
        `
      layout(location=0) in vec2 a;
      layout(location=1) in vec2 b;
      layout(location=2) in vec2 coord;
      uniform float width;
      out vec2 uv;
      void main(){
        uv=coord;
        vec2 d=b-a; d/=max(.0001,length(d));
        gl_Position=screen(a+vec2(-d.y,d.x)*coord.y*width);
      }`,
      `
      in vec2 uv;
      uniform vec3 tint;
      uniform float level;
      void main(){
        float q=uv.x,y=uv.y;
        float edge=pow(1.-q,1.25)*level;
        float fine=exp(-abs(y)*21.)+.46*exp(-abs(y-.22+.042*sin(25.*q))*36.);
        float haze=.48*exp(-abs(y)*4.)+.13*exp(-abs(y+.24+.03*sin(q*16.))*18.);
        color=vec4(edge*(tint*(haze+1.2*fine)+vec3(.59,.9,1.)*fine),0.);
      }`,
    );
    const body = program(
      rect +
        `
      uniform vec2 center;
      uniform float radius;
      out vec2 point;
      void main(){
        point=corners()*4.5;
        gl_Position=screen(center+point*radius);
      }`,
      `
      in vec2 point;
      uniform float opacity, angle, bulge;
      uniform int star;
      uniform float second;
      float hash(vec3 q){
        q=fract(q*.1031);
        q+=dot(q,q.yzx+31.32);
        return fract((q.x+q.y)*q.z);
      }
      float noise(vec3 q){
        vec3 p=floor(q),u=fract(q);u=u*u*(3.-2.*u);
        vec3 a=vec3(1.,0.,0.);
        return mix(mix(mix(hash(p),hash(p+a.xyy),u.x),
          mix(hash(p+a.yxy),hash(p+a.xxy),u.x),u.y),
          mix(mix(hash(p+a.yyx),hash(p+a.xyx),u.x),
          mix(hash(p+a.yxx),hash(p+1.),u.x),u.y),u.z);
      }
      float fbm(vec3 p){
        float f=0.,s=.56;
        for(int j=0;j<4;j++){
          f+=s*noise(p);p=2.13*p.yzx+vec3(3.4,2.7,1.17);s*=.46;
        }
        return f;
      }
      vec3 surface(vec3 n){
        float t=clock*.22+second*3.7;
        vec3 p=vec3(n.x*cos(t)-n.z*sin(t),n.y,n.z*cos(t)+n.x*sin(t));
        float flow=fbm(3.1*p+.06*clock);
        float cells=fbm(p*6.2+flow*2.4);
        float hot=.575*cells+.365*flow+.145*pow(1.-abs(2.*fbm(p*8.+flow+cells)-1.),3.)+.086;
        vec3 cool=mix(vec3(.018,.165,.49),vec3(.02,.26,.57),second);
        vec3 gas=mix(cool,vec3(.15,.69,1.),smoothstep(.31,.74,hot));
        gas=mix(gas,vec3(.96,1.,1.),smoothstep(.60,.80,hot));
        float light=dot(n,normalize(vec3(-.46,-.74,.64)));
        float rim=pow(1.-n.z,1.46);
        return gas*(.65+.56*max(light,0.))+vec3(.30,.92,1.)*rim+vec3(.95)*smoothstep(.53,.92,rim);
      }
      void main(){
        vec2 axis=vec2(cos(angle),sin(angle));
        vec2 v=point+axis*dot(axis,point)*(1./(1.+bulge)-1.);
        v+=(point-axis*dot(axis,point))*bulge*.6;
        float r=length(v),d=max(0.,r-1.),a=atan(v.y,v.x+.000001);
        if(r>4.35)discard;
        float aa=max(.006,.68*fwidth(r));
        float mask=1.-smoothstep(1.-aa,1.+aa,r);
        vec3 light,core;
        if(star==1){
          float rays=.54+.25*sin(39.*a+.41*clock+cos(17.*a))+.20*sin(107.*a-.24*clock);
          vec3 tint=mix(vec3(.06,.43,1.),vec3(.06,.60,1.),second);
          light=tint*(.51*exp(-1.43*d)+.082*exp(-.45*d));
          light+=vec3(.37,.85,1.)*exp(-6.6*d)*(.82+.63*rays)+vec3(1.)*exp(-26.*d);
          light+=vec3(.19,.56,1.)*exp(-abs(point.y)*21.-abs(point.x)*.63);
          core=r<1.05?surface(vec3(v,sqrt(max(0.,1.-r*r)))):vec3(0.);
        }else{
          float caustic=.5+.5*cos(a+1.68-.43*second+.23*sin(clock*.65));
          float twist=sin(3.*a-.43*clock+1.6*sin(a+7.*d));
          float arc=.5+.5*cos(2.*a-.34*clock+twist);
          float tintFrac=smoothstep(.59,1.,caustic+.40*second);
          vec3 tint=mix(vec3(.17,.62,1.),vec3(1.,.51,.14),tintFrac);
          float grain=.67+.33*sin(69.*d+twist+1.9*a);
          light=tint*((.24+.52*arc)*exp(-4.9*d)*grain+.18*exp(-1.62*d));
          light+=mix(tint,vec3(1.),.63)*(1.72+.46*caustic)*exp(-37.*abs(d-.018));
          light+=tint*(.61+.45*arc)*exp(-46.*abs(d-.105-.025*twist));
          light+=tint*pow(arc,2.)*.58*exp(-25.*abs(d-.24-.078*twist));
          core=vec3(.002,.006,.014)+tint*.16*pow(min(1.,r),12.);
        }
        light*=1.-smoothstep(2.4,4.34,r);
        color=opacity*vec4(mix(light,core,mask),mask);
      }`,
    );
    const N = 222;
    const grid = new Float32Array((N + 1) ** 2 * 2),
      indices = new Uint16Array(N * N * 6);
    for (let y = 0, j = 0; y <= N; y++)
      for (let x = 0; x <= N; x++) {
        const i = y * (N + 1) + x;
        grid[i * 2] = ((x / N) * 2 - 1) * extent;
        grid[i * 2 + 1] = ((y / N) * 2 - 1) * extent;
        if (x < N && y < N) {
          indices.set([i, i + 1, i + N + 1, i + 1, i + N + 2, i + N + 1], j);
          j += 6;
        }
      }
    function bind(data, target = gl.ARRAY_BUFFER) {
      const id = gl.createBuffer();
      gl.bindBuffer(target, id);
      gl.bufferData(target, data, gl.STATIC_DRAW);
      return id;
    }
    function attr(k, stride, offset) {
      gl.enableVertexAttribArray(k);
      gl.vertexAttribPointer(k, 2, gl.FLOAT, false, stride * 4, offset * 4);
    }
    const mesh = gl.createVertexArray();
    gl.bindVertexArray(mesh);
    bind(grid);
    attr(0, 2, 0);
    bind(indices, gl.ELEMENT_ARRAY_BUFFER);
    const trails = gl.createVertexArray(),
      strip = new Float32Array((points + 1) * 2 * 6);
    gl.bindVertexArray(trails);
    const buf = bind(strip);
    attr(0, 6, 0);
    attr(1, 6, 2);
    attr(2, 6, 4);
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    function quad() {
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    return (f) => {
      const { w, h, x0, y0, scale, arms, view, pitch, roll, current, bodies, join, bns, mixed } = f;
      if (gl.isContextLost()) return;
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      let u = sky(f);
      gl.uniform2f(u.center, x0, y0);
      quad();
      u = field(f);
      gl.uniform2f(u.center, x0, y0);
      gl.uniform2f(u.arms, ...arms);
      gl.uniform2fv(u.modes, modes);
      gl.uniform1f(u.scale, scale);
      gl.uniform1f(u.strength, f.strength);
      gl.uniform3f(u.camera, view, pitch, roll);
      gl.uniform2f(u.separation, current.x, current.y);
      gl.bindVertexArray(mesh);
      gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_SHORT, 0);
      gl.bindVertexArray(trails);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      u = path(f);
      for (let i = 0; i < 2; i++) {
        for (let j = 0; j <= points; j++) {
          const k = 3 * (i * (points + 1) + j),
            n = j === points ? k - 3 : k + 3;
          for (let face = 0; face < 2; face++) {
            const off = j * 12 + face * 6;
            strip[off] = ribbon[k];
            strip[off + 1] = ribbon[k + 1];
            strip[off + 2] = ribbon[n];
            strip[off + 3] = ribbon[n + 1];
            strip[off + 4] = ribbon[k + 2];
            strip[off + 5] = face ? 1 : -1;
          }
        }
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, strip);
        gl.uniform1f(u.width, max(5, scale * 0.25));
        gl.uniform1f(u.level, (1 - join) * (bns ? 1.36 : 1.07));
        const warm = i && !bns && !mixed;
        gl.uniform3f(u.tint, warm ? 0.95 : 0.12, warm ? 0.57 : 0.58, warm ? 0.25 : 1);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 2 * (points + 1));
      }
      gl.bindVertexArray(null);
      u = body(f);
      gl.uniform1f(u.angle, f.angle);
      for (const b of bodies.sort((a, b) => a.depth - b.depth)) {
        if (b.opacity < 0.002) continue;
        gl.uniform1i(u.star, b.star ? 1 : 0);
        gl.uniform1f(u.second, b.i);
        gl.uniform2f(u.center, b.x, b.y);
        gl.uniform1f(u.radius, b.r);
        gl.uniform1f(u.bulge, b.tide);
        gl.uniform1f(u.opacity, b.opacity);
        quad();
      }
    };
  }
  // The same projected wells and delayed quadrupole on browsers without WebGL.
  function canvasRenderer(c) {
    return (f) => {
      const { width, height, project, pixel, arms, current, bodies } = f;
      c.setTransform(pixel, 0, 0, pixel, 0, 0);
      c.clearRect(0, 0, width, height);
      const tint = '85,164,255';
      function vertex(x, y) {
        const r = hypot(x, y);
        const k = min(shells - 2, Math.floor((r / extent) * (shells - 1))),
          u = (r * (shells - 1)) / extent - k;
        const signal =
          ((x * x - y * y) * (modes[2 * k] * (1 - u) + u * modes[2 * k + 2]) +
            2 * x * y * (modes[2 * k + 1] * (1 - u) + u * modes[2 * k + 3])) /
          (0.0001 + r * r);
        const [a, b] = arms;
        const well =
          b / sqrt(0.29 + (x - a * current.x) ** 2 + (y - a * current.y) ** 2) -
          a / sqrt(0.23 + (x - b * current.x) ** 2 + (y - b * current.y) ** 2);
        const z = -0.035 - 0.92 * well + (0.23 * smooth(1.36, 2.95, r) * signal) / (1 + 0.09 * r);
        const p = project(x, y, z);
        return { x: p.x, y: p.y, power: clamp((1 + signal) / 2), fade: 1 - smooth(3, 8.4, r) };
      }
      const bins = Array.from({ length: 13 }, () => new Path2D());
      for (let axis = 0; axis < 2; axis++)
        for (let i = -22; i <= 22; i++) {
          let prev;
          for (let j = -79; j <= 79; j++) {
            const p = axis ? vertex(i * 0.36, j * 0.1) : vertex(j * 0.1, i * 0.36);
            if (prev && p.fade > 0) {
              const path = bins[Math.round(12 * p.fade * (0.25 + 0.37 * p.power + 0.38 * p.power ** 6))];
              path.moveTo(prev.x, prev.y);
              path.lineTo(p.x, p.y);
            }
            prev = p;
          }
        }
      bins.forEach((path, n) => {
        c.lineWidth = 0.92;
        c.strokeStyle = 'rgba(' + tint + ',' + n * 0.055 + ')';
        c.stroke(path);
        if (n >= 7) {
          c.lineWidth = 6;
          c.strokeStyle = 'rgba(30,127,255,' + (n - 6) * 0.012 + ')';
          c.stroke(path);
        }
      });
      c.save();
      c.lineWidth = 1.6;
      c.shadowColor = '#47c8ff';
      c.shadowBlur = 6;
      for (let i = 0; i < 2; i++)
        for (let n = 0; n < points; n++) {
          const a = (i * (points + 1) + n) * 3;
          c.beginPath();
          c.moveTo(ribbon[a], ribbon[a + 1]);
          c.lineTo(ribbon[a + 3], ribbon[a + 4]);
          c.strokeStyle = 'rgba(116,211,255,' + (1 - n / points) * (1 - f.join) + ')';
          c.stroke();
        }
      c.restore();
      for (const b of bodies.sort((a, b) => a.depth - b.depth)) {
        if (!b.r) continue;
        c.save();
        c.globalAlpha = b.opacity;
        c.translate(b.x, b.y);
        c.rotate(f.angle);
        c.scale(1 + b.tide, 1 - 0.6 * b.tide);
        const color = b.star ? '64,204,255' : b.i ? '255,171,87' : tint;
        const g = c.createRadialGradient(0, 0, 0, 0, 0, b.r * 3);
        g.addColorStop(0, b.star ? '#1287e1' : '#010612');
        g.addColorStop(0.24, b.star ? '#61d8ff' : '#010612');
        g.addColorStop(0.318, b.star ? '#e7fcff' : '#060c15');
        g.addColorStop(0.335, '#f5ffff');
        g.addColorStop(0.36, 'rgb(' + color + ')');
        g.addColorStop(0.42, 'rgba(' + color + ',.32)');
        g.addColorStop(1, 'rgba(' + color + ',0)');
        c.fillStyle = g;
        c.fillRect(-3 * b.r, -3 * b.r, 6 * b.r, 6 * b.r);
        c.restore();
      }
    };
  }
  const gl = preferWebGL && canvas.getContext('webgl2', { antialias: false, alpha: true, depth: false });
  if (gl) {
    try {
      renderer = shaderRenderer(gl);
    } catch (error) {
      // A canvas cannot switch context types after a driver rejects a shader.
      console.warn('Switching the orbit to Canvas 2D', error);
      observer.disconnect();
      const fallback = canvas.cloneNode();
      canvas.replaceWith(fallback);
      return binaryScene(fallback, compact, invalidate, false);
    }
    canvas.addEventListener('webglcontextlost', (event) => event.preventDefault());
    canvas.addEventListener('webglcontextrestored', () => {
      renderer = shaderRenderer(gl);
      invalidate();
    });
  } else renderer = canvasRenderer(canvas.getContext('2d'));
  return { render, reset, dragging: () => !!drag };
}
