/* 3D 分割视图：纯原生 WebGL 渲染 marching-cubes 等值面资产。
   数据来自 GET /api/runs/{run_id}/visual3d（base64 缓冲，单位 mm），
   标签配色与 2D 切片墙一致；交互：左键拖拽旋转、滚轮缩放、标签显隐。
   无第三方库、无构建链。 */
const V3D = {
  gl: null, canvas: null, program: null,
  uMvp: null, uColor: null, uLight: null, uFlat: null,
  labels: [],            // {name,label,color,positions,normals,indices,vbo,nbo,ibo,count,visible}
  axes: [],              // {vbo,nbo,negVbo,tip,color,count,el}
  yaw: 0.7, pitch: 0.45, dist: 0, center: [0, 0, 0], size: 1,
  dragging: false, lastX: 0, lastY: 0, dirty: true, raf: 0, bound: false,
};

const V3D_VS = `
attribute vec3 a_pos; attribute vec3 a_normal;
uniform mat4 u_mvp; varying vec3 v_normal;
void main(){ v_normal = a_normal; gl_Position = u_mvp * vec4(a_pos, 1.0); }`;
const V3D_FS = `
precision mediump float; varying vec3 v_normal;
uniform vec3 u_color; uniform vec3 u_light; uniform float u_flat;
void main(){
  vec3 c;
  if(u_flat > 0.5){ c = u_color; }
  else {
    vec3 n = normalize(v_normal); vec3 l = normalize(u_light);
    float d = max(dot(n, l), 0.0); float back = max(dot(n, -l), 0.0) * 0.15;
    c = u_color * (0.32 + 0.68 * d + back);
  }
  gl_FragColor = vec4(c, 1.0);
}`;

/* 解剖轴指示：与切片墙约定一致 X=矢状、Y=冠状、Z=轴位（颜色沿用 2D 色板前三个） */
const V3D_AXES = [
  {name: 'X', hint: '矢状', dir: [1, 0, 0], color: [255, 82, 82]},
  {name: 'Y', hint: '冠状', dir: [0, 0, -1], color: [82, 214, 128]},
  {name: 'Z', hint: '轴位', dir: [0, 1, 0], color: [82, 158, 255]},
];

function v3dDecode(base64, Type){
  const bin = atob(base64);
  const buf = new Uint8Array(bin.length);
  for(let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
  return new Type(buf.buffer);
}

/* 小型 4x4 矩阵工具（列主序，与 WebGL uniformMatrix4fv 一致） */
function v3dPerspective(fovY, aspect, near, far){
  const f = 1 / Math.tan(fovY / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function v3dLookAt(eye, target, up){
  const z = v3dNorm(v3dSub(eye, target));
  const x = v3dNorm(v3dCross(up, z));
  const y = v3dCross(z, x);
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -v3dDot(x,eye), -v3dDot(y,eye), -v3dDot(z,eye), 1]);
}
function v3dMul(a, b){ /* a * b (4x4) */
  const o = new Float32Array(16);
  for(let c = 0; c < 4; c++) for(let r = 0; r < 4; r++){
    let s = 0; for(let k = 0; k < 4; k++) s += a[k*4+r] * b[c*4+k];
    o[c*4+r] = s;
  }
  return o;
}
const v3dSub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const v3dDot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const v3dCross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
function v3dNorm(a){ const l = Math.hypot(a[0],a[1],a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }

/* 医学轴到屏幕轴的映射：Z（轴位）向上，y 指向观察者，保持右手系 */
function v3dModel(p){ return [p[0], p[2], -p[1]]; }

async function showVisual3d(runId){
  $('visual3d-panel').style.display = 'none';
  if(!runId) return;
  let asset;
  try{ asset = await api('/api/runs/' + encodeURIComponent(runId) + '/visual3d'); }
  catch(e){ return; }
  if(!asset.labels || !asset.labels.length) return;
  V3D.labels = asset.labels.map(m => ({
    name: m.name, label: m.label, color: m.color, visible: true,
    positions: v3dDecode(m.positions, Float32Array),
    normals: v3dDecode(m.normals, Float32Array),
    indices: v3dDecode(m.indices, Uint32Array),
    vbo: null, nbo: null, ibo: null, count: 0,
  }));
  const tris = asset.labels.reduce((s, m) => s + m.triangles, 0);
  $('visual3d-status').textContent = `等值面 ${tris} 三角形`
    + (asset.factor > 1 ? ` · 已降采样 ${asset.factor}×` : '')
    + (asset.truncated ? ' · 超上限已截断' : '')
    + ' · 左键拖拽旋转 · 滚轮缩放';
  $('visual3d-panel').style.display = 'block';
  v3dRenderLabels();
  v3dInitRenderer();
}

function v3dRenderLabels(){
  $('visual3d-labels').innerHTML = V3D.labels.map((l, i) => {
    const rgb = `rgb(${l.color.join(',')})`;
    return `<label class="inline"><input type="checkbox" checked data-i="${i}" onchange="v3dToggle(${i}, this.checked)">
      <span class="v3d-swatch" style="background:${rgb}"></span>${esc(l.name)} (${l.label})</label>`;
  }).join('');
}

function v3dToggle(index, checked){
  if(V3D.labels[index]) V3D.labels[index].visible = checked;
  V3D.dirty = true;
}

function v3dShader(gl, type, src){
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if(!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader 编译失败');
  return s;
}

function v3dInitRenderer(){
  const canvas = $('visual3d-canvas');
  const gl = canvas.getContext('webgl', {antialias: true}) || canvas.getContext('experimental-webgl', {antialias: true});
  if(!gl){ $('visual3d-status').textContent = '浏览器不支持 WebGL，无法显示 3D 视图'; $('visual3d-panel').style.display = 'block'; return; }
  V3D.gl = gl; V3D.canvas = canvas;
  gl.enable(gl.DEPTH_TEST);
  const ext = gl.getExtension('OES_element_index_uint');

  if(V3D.program){ gl.deleteProgram(V3D.program); V3D.program = null; }
  V3D.labels.forEach(l => { if(l.vbo) gl.deleteBuffer(l.vbo); if(l.nbo) gl.deleteBuffer(l.nbo); if(l.ibo) gl.deleteBuffer(l.ibo); });
  V3D.axes.forEach(a => { if(a.vbo) gl.deleteBuffer(a.vbo); if(a.nbo) gl.deleteBuffer(a.nbo); if(a.negVbo) gl.deleteBuffer(a.negVbo); });
  V3D.axes = [];

  const prog = gl.createProgram();
  gl.attachShader(prog, v3dShader(gl, gl.VERTEX_SHADER, V3D_VS));
  gl.attachShader(prog, v3dShader(gl, gl.FRAGMENT_SHADER, V3D_FS));
  gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog, gl.LINK_STATUS)) { $('visual3d-status').textContent = '着色器链接失败'; return; }
  V3D.program = prog;
  V3D.uMvp = gl.getUniformLocation(prog, 'u_mvp');
  V3D.uColor = gl.getUniformLocation(prog, 'u_color');
  V3D.uLight = gl.getUniformLocation(prog, 'u_light');
  V3D.uFlat = gl.getUniformLocation(prog, 'u_flat');

  let unsupported = false;
  for(const l of V3D.labels){
    l.vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, l.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, l.positions, gl.STATIC_DRAW);
    l.nbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, l.nbo);
    gl.bufferData(gl.ARRAY_BUFFER, l.normals, gl.STATIC_DRAW);
    let indices = l.indices, type = gl.UNSIGNED_INT;
    if(!ext){
      if(l.positions.length / 3 <= 65535){
        indices = new Uint16Array(l.indices); type = gl.UNSIGNED_SHORT;
      } else unsupported = true;
    }
    l.indexType = type;
    l.ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, l.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    l.count = l.indices.length;
  }
  if(unsupported) $('visual3d-status').textContent = 'WebGL 不支持 32 位索引且网格过大，部分标签未显示';

  // 统计全标签包围盒（已转换到屏幕轴），决定相机初始位置
  let lo = [Infinity,Infinity,Infinity], hi = [-Infinity,-Infinity,-Infinity];
  for(const l of V3D.labels){
    const p = l.positions;
    for(let i = 0; i < p.length; i += 3){
      for(let k = 0; k < 3; k++){ if(p[i+k] < lo[k]) lo[k] = p[i+k]; if(p[i+k] > hi[k]) hi[k] = p[i+k]; }
    }
  }
  V3D.center = [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, (lo[2]+hi[2])/2];
  V3D.size = Math.max(Math.hypot(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]), 1e-3);
  V3D.dist = V3D.size * 1.7;
  v3dBuildAxes();
  V3D.yaw = 0.7; V3D.pitch = 0.45; V3D.dirty = true;
  if(!V3D.bound){ v3dBindEvents(); V3D.bound = true; }
  if(!V3D.raf) v3dLoop();
}

function v3dBuildAxes(){
  const gl = V3D.gl;
  V3D.axes.forEach(a => { if(a.vbo) gl.deleteBuffer(a.vbo); if(a.nbo) gl.deleteBuffer(a.nbo); });
  V3D.axes = [];
  const container = document.getElementById('visual3d-axis-labels');
  if(!container) return;
  container.innerHTML = '';
  for(const ax of V3D_AXES){
    const tip = [ax.dir[0]*0.8, ax.dir[1]*0.8, ax.dir[2]*0.8];
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 0, tip[0], tip[1], tip[2]]), gl.STATIC_DRAW);
    const nbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(6), gl.STATIC_DRAW);
    const el = document.createElement('span');
    el.className = 'v3d-axis';
    el.style.color = `rgb(${ax.color.join(',')})`;
    el.textContent = ax.name;
    el.title = `${ax.name} 轴 · ${ax.hint}`;
    container.appendChild(el);
    V3D.axes.push({vbo, nbo, tip, color: ax.color, el});
  }
}

/* 箭头网格（三角形soup，法线参与光照）：沿 dir 方向的杆 + 锥头，厚度不依赖 gl.lineWidth */
function v3dArrowTriangles(dir){
  const seg = 10, r1 = 0.05, a1 = 0.55, r2 = 0.14, a2 = 0.8;
  const h = Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = v3dNorm(v3dCross(dir, h));
  const w = v3dCross(dir, u);
  const P = [], N = [];
  const point = (t, r, along) => {
    const c = Math.cos(t), s = Math.sin(t);
    const rd = [u[0]*c + w[0]*s, u[1]*c + w[1]*s, u[2]*c + w[2]*s];
    return [[dir[0]*along + rd[0]*r, dir[1]*along + rd[1]*r, dir[2]*along + rd[2]*r], rd];
  };
  const tri = (p1, n1, p2, n2, p3, n3) => { P.push(...p1, ...p2, ...p3); N.push(...n1, ...n2, ...n3); };
  const nd = dir.map(x => -x);
  for(let i = 0; i < seg; i++){
    const t0 = i / seg * Math.PI * 2, t1 = (i + 1) / seg * Math.PI * 2;
    const [A0, nA] = point(t0, r1, 0), [A1, nA1] = point(t1, r1, 0);
    const [B0, nB] = point(t0, r1, a1), [B1, nB1] = point(t1, r1, a1);
    const [C0] = point(t0, r2, a1), [C1] = point(t1, r2, a1);
    const center = [dir[0]*a1, dir[1]*a1, dir[2]*a1];
    const tipP = [dir[0]*a2, dir[1]*a2, dir[2]*a2];
    const Lh = a2 - a1;
    const nC0 = v3dNorm([nA[0]*Lh + dir[0]*r2, nA[1]*Lh + dir[1]*r2, nA[2]*Lh + dir[2]*r2]);
    const nC1 = v3dNorm([nB[0]*Lh + dir[0]*r2, nB[1]*Lh + dir[1]*r2, nB[2]*Lh + dir[2]*r2]);
    tri([0,0,0], nd, A0, nd, A1, nd);                 // 杆底盖
    tri(A0, nA, B0, nB, B1, nB1);                      // 杆侧面
    tri(A0, nA, B1, nB1, A1, nA1);
    tri(center, dir, B0, dir, B1, dir);                // 杆顶盖
    tri(B0, dir, B1, dir, C1, dir);                    // 锥底环面
    tri(B0, dir, C1, dir, C0, dir);
    tri(C0, nC0, C1, nC1, tipP, dir);                  // 锥侧面到箭尖
  }
  return {positions: new Float32Array(P), normals: new Float32Array(N), count: P.length / 3};
}

function v3dBuildAxes(){
  const gl = V3D.gl;
  V3D.axes.forEach(a => { if(a.vbo) gl.deleteBuffer(a.vbo); if(a.nbo) gl.deleteBuffer(a.nbo); if(a.negVbo) gl.deleteBuffer(a.negVbo); });
  V3D.axes = [];
  const container = document.getElementById('visual3d-axis-labels');
  if(!container) return;
  container.innerHTML = '';
  for(const ax of V3D_AXES){
    const geo = v3dArrowTriangles(ax.dir);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, geo.positions, gl.STATIC_DRAW);
    const nbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nbo);
    gl.bufferData(gl.ARRAY_BUFFER, geo.normals, gl.STATIC_DRAW);
    // 负方向：暗色短线，示意完整坐标轴交叉
    const negVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, negVbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -ax.dir[0]*0.12, -ax.dir[1]*0.12, -ax.dir[2]*0.12,
      -ax.dir[0]*0.55, -ax.dir[1]*0.55, -ax.dir[2]*0.55,
    ]), gl.STATIC_DRAW);
    const el = document.createElement('span');
    el.className = 'v3d-axis';
    el.style.color = `rgb(${ax.color.join(',')})`;
    el.textContent = '+' + ax.name;
    el.title = `+${ax.name} 轴 · ${ax.hint}`;
    container.appendChild(el);
    V3D.axes.push({vbo, nbo, negVbo, tip: ax.dir.map(x => x*0.8), color: ax.color, count: geo.count, el});
  }
}

/* 左下角轴向指示器：独立小视口，仅随视角旋转，不遮挡分割体 */
function v3dAxisViewMatrix(){
  const dir = [Math.cos(V3D.pitch)*Math.sin(V3D.yaw), Math.sin(V3D.pitch), Math.cos(V3D.pitch)*Math.cos(V3D.yaw)];
  const eye = dir.map(v => v * 3.2);
  const z = v3dNorm(eye);
  const x = v3dNorm(v3dCross([0, 1, 0], z));
  const y = v3dCross(z, x);
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -v3dDot(x,eye), -v3dDot(y,eye), -v3dDot(z,eye), 1]);
}

function v3dUpdateAxisLabels(mvp, vpSize){
  const c = V3D.canvas;
  const scale = (c.clientWidth / c.width) || 1;
  for(const a of V3D.axes){
    const lx = a.tip[0]*1.3, ly = a.tip[1]*1.3, lz = a.tip[2]*1.3;
    const cx = mvp[0]*lx + mvp[4]*ly + mvp[8]*lz + mvp[12];
    const cy = mvp[1]*lx + mvp[5]*ly + mvp[9]*lz + mvp[13];
    const cw = mvp[3]*lx + mvp[7]*ly + mvp[11]*lz + mvp[15];
    if(cw <= 0){ a.el.style.display = 'none'; continue; }
    a.el.style.display = 'block';
    a.el.style.left = `${c.offsetLeft + (cx/cw + 1) / 2 * vpSize * scale}px`;
    a.el.style.top = `${c.offsetTop + c.clientHeight - (cy/cw + 1) / 2 * vpSize * scale}px`;
  }
}

function v3dBindEvents(){
  const c = V3D.canvas;
  c.addEventListener('mousedown', e => { if(e.button === 0){ V3D.dragging = true; V3D.lastX = e.clientX; V3D.lastY = e.clientY; e.preventDefault(); } });
  window.addEventListener('mouseup', () => { V3D.dragging = false; });
  window.addEventListener('mousemove', e => {
    if(!V3D.dragging) return;
    V3D.yaw += (e.clientX - V3D.lastX) * 0.01;
    V3D.pitch = Math.max(-1.5, Math.min(1.5, V3D.pitch + (e.clientY - V3D.lastY) * 0.01));
    V3D.lastX = e.clientX; V3D.lastY = e.clientY; V3D.dirty = true;
  });
  c.addEventListener('wheel', e => {
    e.preventDefault();
    V3D.dist = Math.max(V3D.size * 0.3, Math.min(V3D.size * 10, V3D.dist * Math.exp(e.deltaY * 0.001)));
    V3D.dirty = true;
  }, {passive: false});
}

function v3dLoop(){
  if(V3D.dirty){ V3D.dirty = false; try{ v3dDraw(); }catch(e){ /* 渲染异常不阻塞页面 */ } }
  V3D.raf = requestAnimationFrame(v3dLoop);
}

function v3dDraw(){
  const gl = V3D.gl, c = V3D.canvas;
  if(!gl || !V3D.program) return;
  gl.viewport(0, 0, c.width, c.height);
  gl.clearColor(0.059, 0.09, 0.165, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const eye = [
    V3D.center[0] + V3D.dist * Math.cos(V3D.pitch) * Math.sin(V3D.yaw),
    V3D.center[1] + V3D.dist * Math.sin(V3D.pitch),
    V3D.center[2] + V3D.dist * Math.cos(V3D.pitch) * Math.cos(V3D.yaw),
  ];
  const proj = v3dPerspective(40 * Math.PI / 180, c.width / c.height, V3D.size / 100, V3D.size * 20);
  const mvp = v3dMul(proj, v3dLookAt(eye, V3D.center, [0, 1, 0]));
  const light = v3dNorm(v3dNorm(v3dSub(eye, V3D.center)).map((v, i) => v + [0, 1, 0.3][i] * 0.7));
  gl.useProgram(V3D.program);
  gl.uniformMatrix4fv(V3D.uMvp, false, mvp);
  gl.uniform3fv(V3D.uLight, light);
  const aPos = gl.getAttribLocation(V3D.program, 'a_pos');
  const aNor = gl.getAttribLocation(V3D.program, 'a_normal');
  for(const l of V3D.labels){
    if(!l.visible || !l.count) continue;
    gl.bindBuffer(gl.ARRAY_BUFFER, l.vbo);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, l.nbo);
    gl.enableVertexAttribArray(aNor);
    gl.vertexAttribPointer(aNor, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, l.ibo);
    gl.uniform3fv(V3D.uColor, [l.color[0]/255, l.color[1]/255, l.color[2]/255]);
    gl.drawElements(gl.TRIANGLES, l.count, l.indexType, 0);
  }
  // 左下角解剖轴指示器：独立小视口（仅旋转），清深度后绘制，不遮挡分割体
  if(V3D.axes.length){
    const vp = 110;
    const mvpAxis = v3dMul(v3dPerspective(40 * Math.PI / 180, 1, 0.1, 10), v3dAxisViewMatrix());
    gl.viewport(0, 0, vp, vp);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(V3D.uMvp, false, mvpAxis);
    for(const a of V3D.axes){
      gl.bindBuffer(gl.ARRAY_BUFFER, a.vbo);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, a.nbo);
      gl.enableVertexAttribArray(aNor);
      gl.vertexAttribPointer(aNor, 3, gl.FLOAT, false, 0, 0);
      gl.uniform3fv(V3D.uColor, [a.color[0]/255, a.color[1]/255, a.color[2]/255]);
      gl.drawArrays(gl.TRIANGLES, 0, a.count);
    }
    // 负方向暗色短线
    gl.uniform1f(V3D.uFlat, 1.0);
    for(const a of V3D.axes){
      gl.bindBuffer(gl.ARRAY_BUFFER, a.negVbo);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, a.nbo);
      gl.enableVertexAttribArray(aNor);
      gl.vertexAttribPointer(aNor, 3, gl.FLOAT, false, 0, 0);
      gl.uniform3fv(V3D.uColor, [a.color[0]/255*0.45, a.color[1]/255*0.45, a.color[2]/255*0.45]);
      gl.drawArrays(gl.LINES, 0, 2);
    }
    gl.uniform1f(V3D.uFlat, 0.0);
    gl.viewport(0, 0, c.width, c.height);
    v3dUpdateAxisLabels(mvpAxis, vp);
  }
}
