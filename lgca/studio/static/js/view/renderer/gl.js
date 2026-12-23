// Small helpers around WebGL2: programs with their uniforms, textures of numbers.

export class Program {
  /** `defines`: `{SMOOTH: 1}` becomes `#define SMOOTH 1` in both shaders. */
  constructor(gl, { vertex, fragment }, name, defines = {}) {
    const head = Object.entries(defines).map(([key, value]) => `#define ${key} ${Number(value)}\n`).join('');
    this.gl = gl; this.handle = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type); gl.shaderSource(shader, source.replace('#version 300 es\n', `#version 300 es\n${head}`)); gl.compileShader(shader); gl.attachShader(this.handle, shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(`shader ${name}: ${gl.getShaderInfoLog(shader)}`);
      gl.deleteShader(shader);
    }
    gl.linkProgram(this.handle);
    if (!gl.getProgramParameter(this.handle, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`shader ${name}: ${gl.getProgramInfoLog(this.handle)}`);
    this.uniforms = {}; let unit = 0;
    const count = gl.getProgramParameter(this.handle, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < count; i += 1) {
      const active = gl.getActiveUniform(this.handle, i), location = gl.getUniformLocation(this.handle, active.name);
      this.uniforms[active.name] = { location, type: active.type, unit: active.type === gl.SAMPLER_2D || active.type === gl.UNSIGNED_INT_SAMPLER_2D ? unit++ : -1 };
    }
  }
  /** Set uniforms by name (texture objects for samplers); names that the program does not use are ignored. */
  set(values) {
    const { gl, uniforms } = this;
    for (const name in values) {
      const uniform = uniforms[name], v = values[name]; if (!uniform || v === undefined) continue;
      const l = uniform.location;
      switch (uniform.type) {
        case gl.SAMPLER_2D: case gl.UNSIGNED_INT_SAMPLER_2D: gl.activeTexture(gl.TEXTURE0 + uniform.unit); gl.bindTexture(gl.TEXTURE_2D, v); gl.uniform1i(l, uniform.unit); break;
        case gl.FLOAT: gl.uniform1f(l, v); break;
        case gl.INT: case gl.BOOL: gl.uniform1i(l, v); break;
        case gl.FLOAT_VEC2: gl.uniform2fv(l, v); break;
        case gl.FLOAT_VEC3: gl.uniform3fv(l, v); break;
        case gl.FLOAT_VEC4: gl.uniform4fv(l, v); break;
        case gl.INT_VEC3: gl.uniform3iv(l, v); break;
        case gl.INT_VEC4: gl.uniform4iv(l, v); break;
        case gl.FLOAT_MAT4: gl.uniformMatrix4fv(l, false, v); break;
        default: throw new Error(`uniform ${name} has an unknown type`);
      }
    }
    return this;
  }
  use() { this.gl.useProgram(this.handle); return this; }
}

/** A texture of numbers, filled from typed arrays; allocated again only when its size or format changes. */
export class DataTexture {
  constructor(gl, { filter = 'nearest', wrap = 'clamp' } = {}) {
    this.gl = gl; this.handle = gl.createTexture(); this.key = '';
    gl.bindTexture(gl.TEXTURE_2D, this.handle);
    const f = filter === 'linear' ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, f); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap === 'repeat' ? gl.REPEAT : gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  }
  /** `format`: 'r', 'rg', 'rgbaf' (Float32), 'pairs' (two Uint32) or 'rgba' (bytes). */
  allocate(format, width, height) {
    const { gl } = this, key = `${format}:${width}x${height}`;
    this.kind = { r: [gl.R32F, gl.RED, gl.FLOAT], rg: [gl.RG32F, gl.RG, gl.FLOAT], rgbaf: [gl.RGBA32F, gl.RGBA, gl.FLOAT], pairs: [gl.RG32UI, gl.RG_INTEGER, gl.UNSIGNED_INT], rgba: [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE] }[format];
    gl.bindTexture(gl.TEXTURE_2D, this.handle); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (key === this.key) return;
    this.key = key; this.width = width; this.height = height;
    gl.texImage2D(gl.TEXTURE_2D, 0, this.kind[0], width, height, 0, this.kind[1], this.kind[2], null);
  }
  fill(format, width, height, data) { this.allocate(format, width, height); this.write(0, height, data); }
  write(row, rows, data, offset = 0) { const { gl } = this; gl.bindTexture(gl.TEXTURE_2D, this.handle); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, row, this.width, rows, this.kind[1], this.kind[2], data, offset); }
}
