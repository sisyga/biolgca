// The GLSL programs. Values per node live in textures that are read by node index (`texel`); what is not a
// number arrives as NOTHING. Colours leave the shaders with premultiplied alpha.

export const NOTHING = -3e38;

const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; precision highp usampler2D;
uniform ivec3 u_dims; uniform int u_geometry;   // 0 line, 1 square, 2 hexagonal, 3 cubic or Moore
uniform int u_texwidth;
const float DY = 0.8660254037844386; const float TAU = 6.283185307179586;
ivec2 texel(int i) { return ivec2(i % u_texwidth, i / u_texwidth); }
float rowShift(int y) { return (u_geometry == 2 && (y & 1) == 0) ? 0.5 : 0.0; }
// Sprites are quads of an index buffer: the corner of vertex n is n % 4, the sprite n / 4.
vec2 cornerOf(int vertex) { return vec2(vertex & 1, (vertex >> 1) & 1) * 2.0 - 1.0; }
vec3 nodePosition(int i) {
  int plane = u_dims.y * u_dims.z, x = i / plane, rest = i % plane, y = rest / u_dims.z, z = rest % u_dims.z;
  return u_geometry == 2 ? vec3(float(x) + rowShift(y), float(y) * DY, 0.0) : vec3(x, y, z);
}
`;

// The value of a node and how it is coloured, shared by planes, slices and spheres.
const COLOUR = `
uniform sampler2D u_values, u_lut, u_cyclic;
uniform int u_kind;            // 0 nothing, 1 scalar, 2 direction, 3 colours
uniform vec2 u_range; uniform bool u_paper; uniform bool u_blankZero;
vec4 colourOf(vec4 v) {        // straight colour and opacity
  if (u_kind == 0) return vec4(0.0);
  if (u_kind == 1) {
    if (v.x < -1e38) return vec4(0.0);
    float t = clamp((v.x - u_range.x) / max(u_range.y - u_range.x, 1e-30), 0.0, 1.0);
    float seen = u_blankZero ? smoothstep(0.0, 0.04, t) : 1.0;
    return vec4(texture(u_lut, vec2((t * 255.0 + 0.5) / 256.0, 0.5)).rgb, seen);
  }
  if (u_kind == 2) {
    float size = length(v.xyz), t = clamp(size / max(u_range.y, 1e-30), 0.0, 1.0);
    if (size < 1e-6) return size > 0.0 ? vec4(u_paper ? vec3(0.8, 0.83, 0.85) : vec3(0.17, 0.215, 0.245), 1.0) : vec4(0.0);   // cells, but no net movement
    vec3 hue = texture(u_cyclic, vec2(atan(v.y, v.x) / TAU, 0.5)).rgb;
    return u_paper ? vec4(hue * 0.86, 0.25 + 0.75 * t) : vec4(hue * (0.3 + 0.7 * pow(t, 0.7)), 1.0);
  }
  return v;
}
`;

const PLANE_LATTICE = `
bool nearest(vec2 w, out ivec2 ij, out vec2 local) {
  if (u_geometry == 2) {
    int row = int(floor(w.y / DY + 0.5)); float best = 1e9;
    for (int j = row - 1; j <= row + 1; j++) {
      float shift = rowShift(j), i = floor(w.x - shift + 0.5); vec2 d = vec2(w.x - shift - i, w.y - float(j) * DY);
      if (dot(d, d) < best) { best = dot(d, d); ij = ivec2(int(i), j); local = d; }
    }
  } else { vec2 r = floor(w + 0.5); ij = ivec2(r); local = w - r; }
  return ij.x >= 0 && ij.y >= 0 && ij.x < u_dims.x && ij.y < u_dims.y;
}
float edgeDistance(vec2 d) {     // from the outline of the node, node spacings
  if (u_geometry == 2) return 0.5 - max(abs(d.x), max(abs(dot(d, vec2(0.5, DY))), abs(dot(d, vec2(-0.5, DY)))));
  return 0.5 - max(abs(d.x), abs(d.y));
}
vec4 nodeValue(sampler2D data, int i, int j) {
  if (i < 0 || j < 0 || i >= u_dims.x || j >= u_dims.y) return vec4(NOTHING);
  return texelFetch(data, texel(i * u_dims.y + j), 0);
}
void add(sampler2D data, int i, int j, float w, inout vec4 sum, inout float weight) {
  vec4 v = nodeValue(data, i, j); if (v.x > -1e38) { sum += v * w; weight += w; }
}
// Between the nodes: linear on triangles (hexagonal) or bilinear (square).
vec4 between(sampler2D data, vec2 w) {
  vec4 sum = vec4(0.0); float weight = 0.0;
  if (u_geometry == 2) {
    float row = w.y / DY; int j = int(floor(row)); float f = row - float(j), shift = rowShift(j), q = w.x - shift - 0.5 * f; int i = int(floor(q)); float g = q - float(i);
    int up = i + int(shift + 0.5 - rowShift(j + 1) + 0.01);
    if (g + f < 1.0) { add(data, i, j, 1.0 - g - f, sum, weight); add(data, i + 1, j, g, sum, weight); add(data, up, j + 1, f, sum, weight); }
    else { add(data, i + 1, j, 1.0 - f, sum, weight); add(data, up, j + 1, 1.0 - g, sum, weight); add(data, up + 1, j + 1, g + f - 1.0, sum, weight); }
  } else {
    ivec2 o = ivec2(floor(w)); vec2 f = w - vec2(o);
    add(data, o.x, o.y, (1.0 - f.x) * (1.0 - f.y), sum, weight); add(data, o.x + 1, o.y, f.x * (1.0 - f.y), sum, weight);
    add(data, o.x, o.y + 1, (1.0 - f.x) * f.y, sum, weight); add(data, o.x + 1, o.y + 1, f.x * f.y, sum, weight);
  }
  return weight > 0.02 ? sum / weight : vec4(NOTHING);
}
// Smooth weights over the nodes around, for contour lines without kinks.
float blurred(sampler2D data, vec2 w) {
  float h = u_geometry == 2 ? DY : 1.0, sum = 0.0, weight = 0.0; int row = int(floor(w.y / h));
  for (int j = row - 1; j <= row + 2; j++) { float shift = rowShift(j); int col = int(floor(w.x - shift));
    for (int i = col - 1; i <= col + 2; i++) {
      vec2 d = vec2(w.x - shift - float(i), w.y - float(j) * h); float k = max(0.0, 1.0 - dot(d, d) / 3.2); k = k * k * k;
      float v = nodeValue(data, i, j).x; if (v > -1e38) { sum += k * v; weight += k; }
    } }
  return weight > 0.0 ? sum / weight : NOTHING;
}
`;

const QUAD = `#version 300 es
void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(p * 4.0 - 1.0, 0.0, 1.0); }`;

/** The plane of a 2D lattice: ground, field below the cells, heat map, contour lines, outlines of nodes.
 *  What is not on view is left out when compiling: VALUES, FIELD, SMOOTH, CONTOURS, FINE (four samples per pixel). */
export const plane = {
  vertex: QUAD,
  fragment: `${COMMON.replace('const float DY', `const float NOTHING = ${NOTHING};\nconst float DY`)}${COLOUR}${PLANE_LATTICE}
uniform vec2 u_origin; uniform float u_unit;      // world position of the lower left corner, world units per pixel
uniform float u_opacity;
uniform vec3 u_ground; uniform vec3 u_stage;
uniform sampler2D u_field, u_fieldLut; uniform vec2 u_fieldRange; uniform int u_levels;
uniform vec4 u_contourColour; uniform vec4 u_lineColour; uniform float u_lineWidth;
out vec4 result;
vec3 shade(vec2 w) {
  ivec2 ij; vec2 local;
  if (!nearest(w, ij, local)) return u_stage;
  vec3 colour = u_ground;
#if FIELD
  {
#if SMOOTH
    float v = between(u_field, w).x;
#else
    float v = nodeValue(u_field, ij.x, ij.y).x;
#endif
    if (v > -1e38) { float t = clamp((v - u_fieldRange.x) / max(u_fieldRange.y - u_fieldRange.x, 1e-30), 0.0, 1.0);
      colour = mix(colour, texture(u_fieldLut, vec2((t * 255.0 + 0.5) / 256.0, 0.5)).rgb, 1.0); }
  }
#endif
#if VALUES
  {
    vec4 v = nodeValue(u_values, ij.x, ij.y);
    bool empty = u_kind == 1 && v.x < -1e38;       // a node without a value stays dark, also when smoothed
#if SMOOTH
    if (!empty) v = between(u_values, w);
#endif
    vec4 c = colourOf(v); if (u_kind == 3 && c.a > 0.0) { c.rgb = c.rgb / (u_paper ? c.a : max(c.a, 0.6)); }
    colour = mix(colour, c.rgb, clamp(c.a, 0.0, 1.0) * u_opacity);
  }
#endif
  if (u_lineColour.a > 0.0) colour = mix(colour, u_lineColour.rgb, u_lineColour.a * (1.0 - smoothstep(u_lineWidth * 0.5, u_lineWidth, edgeDistance(local) / u_unit)));
  return colour;
}
void main() {
  vec2 w = u_origin + gl_FragCoord.xy * u_unit;
#if FINE
  vec3 colour = 0.25 * (shade(w + u_unit * vec2(0.125, 0.375)) + shade(w + u_unit * vec2(-0.375, 0.125)) + shade(w + u_unit * vec2(0.375, -0.125)) + shade(w + u_unit * vec2(-0.125, -0.375)));
#else
  vec3 colour = shade(w);
#endif
#if CONTOURS
  {
    ivec2 ij; vec2 local; bool inside = nearest(w, ij, local);
    float v = blurred(u_field, w), level = (v - u_fieldRange.x) / max(u_fieldRange.y - u_fieldRange.x, 1e-30) * float(u_levels), slope = fwidth(level);
    if (inside && v > -1e38 && slope > 1e-7) {
      float line = abs(fract(level - 0.5) - 0.5) / slope, nearestLevel = floor(level + 0.5);
      if (slope < 0.5 && nearestLevel > 0.0 && nearestLevel < float(u_levels)) colour = mix(colour, u_contourColour.rgb, u_contourColour.a * (1.0 - smoothstep(0.25, 1.0, line)));
    }
  }
#endif
  result = vec4(colour, 1.0);
}`,
};

const SLOTS = `
uniform sampler2D u_slots;        // row 0: place and radius of a cell in the slot, 1: its colour, 2: velocity of the channel, 3: place and radius of the channel
uniform int u_S, u_K, u_V; uniform mat4 u_matrix; uniform vec2 u_viewport; uniform float u_scale, u_radius;
`;

// Where a cell still is on its way from the node it came from, as seen from its place there.
const GLIDE = `
uniform float u_glide; uniform vec3 u_periodic;
vec3 behind(vec3 home, int k, inout float seen) {
  if (k >= u_V || u_glide <= 0.0) return vec3(0.0);
  vec3 c = texelFetch(u_slots, ivec2(k, 2), 0).xyz, from = home - c; float way = u_glide;
  int row = int(floor(from.y / (u_geometry == 2 ? DY : 1.0) + 0.5));
  vec3 at = vec3(from.x - rowShift(row), float(row), from.z), last = vec3(u_dims - 1);
  bvec3 low = lessThan(at, vec3(-0.25)), high = greaterThan(at, last + 0.25);
  if (any(low) || any(high)) {             // it came through the boundary
    bool wraps = !((low.x || high.x) && u_periodic.x < 0.5) && !((low.y || high.y) && u_periodic.y < 0.5) && !((low.z || high.z) && u_periodic.z < 0.5);
    if (wraps) seen *= 1.0 - smoothstep(0.35, 0.75, way);   // enters from outside: appears at the edge
    else way = min(way, 0.5 - abs(way - 0.5));              // thrown back by the wall: out and in again
  }
  return c * way;
}
`;

/** Every occupied channel as a luminous particle; a sprite of two triangles per instance. */
export const cells = {
  vertex: `${COMMON}${COLOUR}${SLOTS}${GLIDE}
uniform usampler2D u_list; uniform int u_from;      // pairs (occupied channel, number of cells), and the first of this draw
uniform float u_minimum, u_halo, u_fixedRadius; uniform int u_colouring; uniform bool u_resting;   // u_resting: without those that move, which are arrows
uniform vec4 u_cut; uniform bool u_cutting; uniform vec2 u_depth; uniform float u_jitter;   // u_jitter, 3D: places within a node vary, or rows of nodes make a moire
flat out vec3 v_colour; flat out float v_core, v_strength, v_crowd, v_fog, v_light; flat out vec2 v_way; out vec2 v_at;
void main() {
  uvec2 item = texelFetch(u_list, texel(u_from + gl_VertexID / 4), 0).xy;
  int cell = int(item.x), slots = u_S * u_K, node = cell / slots, slot = cell % slots, k = slot % u_K;
  float n = float(item.y & 0xffffffu); v_light = 1.0;
  vec3 home = nodePosition(node), position = home; vec4 place = texelFetch(u_slots, ivec2(slot, 0), 0); position += place.xyz;
  if (u_dims.z > 1) { v_light = float(item.y >> 24) / 255.0; if (u_cutting) v_light = 0.45 + 0.55 * v_light; position += u_jitter * (fract(sin(vec3(cell, cell + 7, cell + 13) * vec3(0.7919, 0.4871, 0.6131)) * 43758.5453) - 0.5); }
  float seen = 1.0; v_way = k < u_V ? normalize(texelFetch(u_slots, ivec2(k, 2), 0).xy + vec2(0.0, 1e-9)) : vec2(0.0);
  if (u_cutting && dot(home, u_cut.xyz) > u_cut.w + 0.5) seen = 0.0;
  position -= behind(home, k, seen);
  gl_Position = u_matrix * vec4(position, 1.0);
  float radius = u_fixedRadius > 0.0 ? u_fixedRadius : u_radius * place.w * u_scale / gl_Position.w;
  radius *= min(1.8, 1.0 + 0.2 * log2(n)); v_strength = seen; v_crowd = min(1.9, 1.0 + 0.2 * log2(n));
  if (radius < u_minimum) { v_strength *= max(pow(radius / u_minimum, 1.2), u_dims.z > 1 ? 0.5 : 0.0); radius = u_minimum; }     // in space faint cells would not be drawn at all
  v_core = radius;
  v_fog = u_dims.z > 1 ? clamp((gl_Position.w - u_depth.x) / (u_depth.y - u_depth.x), 0.0, 1.0) : 0.0;
  float size = radius * u_halo + 1.0;
  vec2 corner = cornerOf(gl_VertexID);
  v_at = corner * size;
  gl_Position.xy += corner * size * 2.0 / u_viewport * gl_Position.w;
  if (u_colouring == 1) { vec4 c = colourOf(texelFetch(u_values, texel(node), 0)); v_colour = c.a > 0.0 ? c.rgb : vec3(0.5); }
  else v_colour = texelFetch(u_slots, ivec2(slot, 1), 0).rgb;
  if (seen <= 0.0 || (u_resting && k < u_V)) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`,
  fragment: `#version 300 es
precision highp float;
flat in vec3 v_colour; flat in float v_core, v_strength, v_crowd, v_fog, v_light; flat in vec2 v_way; in vec2 v_at;
uniform bool u_paper, u_solid, u_aura; uniform float u_glow, u_nose; uniform vec3 u_stage;      // u_aura: only the light around the cell
out vec4 result;
void main() {
  float d = length(v_at);
  if (u_nose > 0.0 && dot(v_way, v_way) > 0.5) {      // close by, a moving cell is a drop that points where it goes: tangents to the circle meet at 1.9 radii
    float along = dot(v_at, v_way), across = abs(dot(v_at, vec2(-v_way.y, v_way.x)));
    if (along * 0.8503 > across * 0.5263) d = mix(d, along * 0.5263 + across * 0.8503, u_nose);
  }
  float soft = min(0.85, v_core * 0.6), core = 1.0 - smoothstep(v_core - soft, v_core + soft, d);
  if (u_solid) {                              // 3D: near cells hide those behind them
    if (core * v_strength < 0.35) discard;
    vec2 p = v_at / v_core; vec3 normal = vec3(p, sqrt(max(0.0, 1.0 - dot(p, p)))); float lit = max(0.0, dot(normal, normalize(vec3(-0.35, 0.72, 0.6))));
    vec3 c = v_colour * (u_paper ? 0.5 + 0.62 * lit : 0.34 + 0.86 * lit) * mix(u_paper ? 0.55 : 0.36, 1.0, v_light) + vec3(u_paper ? 0.12 : 0.3) * pow(lit, 18.0) * v_light;
    result = vec4(mix(c, u_stage, (u_paper ? 0.6 : 0.66) * v_fog * v_fog), 1.0); return;
  }
  if (u_paper) { float a = core * min(1.0, v_strength); result = vec4(v_colour * a, a); return; }
  float x = d / v_core, halo = (exp(-0.55 * x * x) * 0.55 + 0.16 / (1.0 + x * x * x)) * u_glow * (1.0 - v_fog) * (1.0 - smoothstep(2.6, 3.3, x));
  if (u_aura) { result = vec4(v_colour * halo * (1.0 - core) * v_strength, 0.0); return; }
  vec3 lit = mix(v_colour, vec3(1.0), 0.62 * exp(-3.4 * x * x));
  result = vec4((lit * core + v_colour * halo * v_crowd * (1.0 - 0.9 * core)) * v_strength, core * min(1.0, v_strength) * 0.92);
}`,
};

/** The channels of the visible nodes as rings, empty or not, with a tip in the direction of the channel. */
export const sockets = {
  vertex: `${COMMON}${SLOTS}
uniform ivec4 u_visible; uniform int u_from;
flat out float v_core; flat out vec2 v_way; out vec2 v_at;
void main() {
  int one = u_from + gl_VertexID / 4, which = one / u_K, k = one % u_K; vec4 place = texelFetch(u_slots, ivec2(k, 3), 0);
  int i = u_visible.x + which / u_visible.w, j = u_visible.y + which % u_visible.w;
  vec3 position = nodePosition(i * u_dims.y + j) + place.xyz;
  gl_Position = u_matrix * vec4(position, 1.0);
  v_way = k < u_V ? normalize(texelFetch(u_slots, ivec2(k, 2), 0).xy) : vec2(0.0);
  v_core = place.w * u_scale; float size = v_core * 1.9 + 2.0;
  v_at = cornerOf(gl_VertexID) * size;
  gl_Position.xy += v_at * 2.0 / u_viewport;
}`,
  fragment: `#version 300 es
precision highp float;
flat in float v_core; flat in vec2 v_way; in vec2 v_at; uniform vec4 u_ink; uniform float u_tips; out vec4 result;
void main() {
  float d = length(v_at), a = 1.0 - smoothstep(0.35, 1.15, abs(d - v_core));
  if (u_tips > 0.0 && dot(v_way, v_way) > 0.5) {
    float along = dot(v_at, v_way) - v_core - 0.16 * v_core, across = abs(dot(v_at, vec2(-v_way.y, v_way.x))), length_ = 0.5 * v_core;
    float tip = min(along, (length_ - along) * 0.75 - across); a = max(a, u_tips * smoothstep(-0.5, 0.6, tip));
  }
  if (a <= 0.003) discard;
  result = vec4(u_ink.rgb, 1.0) * a * u_ink.a;
}`,
};

/** Arrows of the flux; blocks of nodes share one when they are small. `u_tinted`: coloured by the number of cells, with a dot where they have no net flux. */
export const arrows = {
  vertex: `${COMMON}${COLOUR}${SLOTS}
uniform bool u_tinted; uniform vec4 u_ink; flat out vec4 v_ink;
uniform sampler2D u_flux; uniform ivec4 u_visible; uniform int u_block; uniform float u_most, u_grow; uniform bool u_axis;   // u_axis: a line without a head, both ways are the same
out float v_side;
const vec2 shape[9] = vec2[9](vec2(-0.5, -1.0), vec2(0.5, -1.0), vec2(0.5, 1.0), vec2(-0.5, -1.0), vec2(0.5, 1.0), vec2(-0.5, 1.0), vec2(0.5, -3.0), vec2(1.0, 0.0), vec2(0.5, 3.0));
void main() {
  int one = gl_VertexID / 9, i0 = (u_visible.x + one / u_visible.w) * u_block, j0 = (u_visible.y + one % u_visible.w) * u_block;
  vec2 sum = vec2(0.0), middle = vec2(0.0); float n = 0.0, cells = 0.0, filled = 0.0;
  for (int i = i0; i < min(i0 + u_block, u_dims.x); i++) for (int j = j0; j < min(j0 + u_block, u_dims.y); j++) {
    int node = i * u_dims.y + j; vec2 one = texelFetch(u_flux, texel(node), 0).xy; sum += u_axis && dot(one, sum) < 0.0 ? -one : one; middle += nodePosition(node).xy; n += 1.0;
    if (u_tinted) { float here = texelFetch(u_values, texel(node), 0).x; cells += here; filled += here > 0.0 ? 1.0 : 0.0; } }
  v_ink = u_ink; if (u_tinted && filled > 0.0) v_ink.rgb = colourOf(vec4(cells / filled)).rgb;
  float size = length(sum) / max(n, 1.0) / max(u_most, 1e-30);
  if (u_tinted && cells > 0.0 && size < 0.02 && gl_VertexID % 9 < 6) {
    vec2 corner = shape[gl_VertexID % 9] * vec2(2.0, 1.0); float dot_ = clamp(float(u_block) * 0.09 * u_scale, 1.0, 5.0) + u_grow;
    gl_Position = u_matrix * vec4(middle / n, 0.0, 1.0); gl_Position.xy += vec2(corner.x - corner.y, corner.x + corner.y) * 0.7 * dot_ * 2.0 / u_viewport; return;
  }
  if (n < 0.5 || size < 0.02) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 way = normalize(sum), side = vec2(-way.y, way.x);
  float span = float(u_block) * 0.86 * u_scale * mix(0.32, 1.0, pow(min(1.0, size * (u_block > 1 ? 1.8 : 1.0)), 0.7)), thick = clamp(span * (u_tinted ? 0.07 : 0.045), 0.8, 4.5);
  vec2 p = shape[gl_VertexID % 9]; float along = p.x * span, across = p.y * thick;
  if (u_axis) { along += u_grow * sign(p.x); across += u_grow * sign(p.y); if (gl_VertexID % 9 > 5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; } }
  else if (gl_VertexID % 9 < 6) { if (p.x > 0.0) along = 0.5 * span - thick * 4.4; along += u_grow * sign(p.x); across += u_grow * sign(p.y); }
  else { along = p.x > 0.75 ? 0.5 * span + u_grow * 2.0 : 0.5 * span - thick * 5.0 - u_grow; across = p.y * thick + u_grow * 1.7 * sign(p.y); if (p.x > 0.75) across = 0.0; }
  gl_Position = u_matrix * vec4(middle / n, 0.0, 1.0);
  gl_Position.xy += (way * along + side * across) * 2.0 / u_viewport;
}`,
  fragment: `#version 300 es
precision highp float; flat in vec4 v_ink; out vec4 result; void main() { result = vec4(v_ink.rgb * v_ink.a, v_ink.a); }`,
};

// An arrow in space, a solid of SIDES faces around: 15 vertices for each, of the shaft, the head, its back and the end of the shaft.
const ARROW = `
flat out vec3 v_colour; flat out float v_fog, v_light; out vec3 v_normal;
void arrow(int vertex, vec3 middle, vec3 way, float size) {
  int side = vertex / 15, corner = vertex % 15; float neck = 0.04 * size, half_ = 0.5 * size, thin = 0.09 * size, wide = 0.25 * size;
  vec3 u = normalize(cross(way, abs(way.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))), w = cross(way, u);
  float from = TAU * float(side) / float(SIDES), to = TAU * float(side + 1) / float(SIDES);
  vec3 a = cos(from) * u + sin(from) * w, b = cos(to) * u + sin(to) * w, p;
  if (corner < 6) { v_normal = corner == 1 || corner > 3 ? b : a; p = v_normal * thin + way * (corner == 2 || corner == 3 || corner == 5 ? neck : -half_); }
  else if (corner < 9) { vec3 o = corner == 6 ? a : corner == 7 ? b : normalize(a + b); p = corner == 8 ? way * half_ : way * neck + o * wide; v_normal = normalize(o * (half_ - neck) + way * wide); }
  else { bool head = corner < 12; int k = corner % 3; v_normal = -way; p = way * (head ? neck : -half_) + (k == 2 ? vec3(0.0) : (k == 0 ? a : b) * (head ? wide : thin)); }
  gl_Position = u_matrix * vec4(middle + p, 1.0); v_fog = clamp((gl_Position.w - u_depth.x) / (u_depth.y - u_depth.x), 0.0, 1.0);
}
`;
const SOLID = `#version 300 es
precision highp float; flat in vec3 v_colour; flat in float v_fog, v_light; in vec3 v_normal; uniform bool u_paper; uniform vec3 u_stage, u_lamp, u_eye; out vec4 result;
void main() {
  vec3 normal = normalize(v_normal); float diffuse = max(0.0, dot(normal, u_lamp)), shine = pow(max(0.0, dot(reflect(-u_lamp, normal), u_eye)), 24.0);
  vec3 lit = v_colour * (u_paper ? 0.55 + 0.55 * diffuse : 0.46 + 0.85 * diffuse) * mix(u_paper ? 0.7 : 0.55, 1.0, v_light) + vec3(0.15) * shine * v_light;
  result = vec4(mix(lit, u_stage, (u_paper ? 0.62 : 0.72) * v_fog * v_fog), 1.0);
}`;

/** Net movement in 3D: arrows, longer and in a stronger colour the more cells move the same way (`movesInSpace` in derive.js). */
export const moves = {
  vertex: `${COMMON}${COLOUR}
uniform sampler2D u_moves; uniform mat4 u_matrix; uniform vec2 u_depth; uniform float u_block;
${ARROW}
void main() {
  int one = gl_VertexID / (15 * SIDES); vec4 at = texelFetch(u_moves, texel(2 * one), 0), way = texelFetch(u_moves, texel(2 * one + 1), 0);
  float size = length(way.xyz), t = clamp((size - u_range.x) / max(u_range.y - u_range.x, 1e-30), 0.0, 1.0);
  v_colour = colourOf(vec4(size)).rgb; v_light = at.w;
  arrow(gl_VertexID % (15 * SIDES), at.xyz, way.xyz / size, u_block * mix(0.75, 1.2, pow(t, 0.8)));
}`,
  fragment: SOLID,
};

/** Cells of a 3D lattice that move, as arrows in their channels; `u_list` as for `cells`. */
export const movers = {
  vertex: `${COMMON}${SLOTS}${GLIDE}
uniform usampler2D u_list; uniform vec4 u_cut; uniform bool u_cutting; uniform vec2 u_depth;
${ARROW}
void main() {
  uvec2 item = texelFetch(u_list, texel(gl_VertexID / (15 * SIDES)), 0).xy; int cell = int(item.x), slots = u_S * u_K, node = cell / slots, slot = cell % slots, k = slot % u_K;
  vec3 home = nodePosition(node); vec4 place = texelFetch(u_slots, ivec2(slot, 0), 0); float seen = 1.0;
  if (k >= u_V || (u_cutting && dot(home, u_cut.xyz) > u_cut.w + 0.5)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec3 middle = home + place.xyz - behind(home, k, seen); if (seen <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  v_colour = texelFetch(u_slots, ivec2(slot, 1), 0).rgb; v_light = float(item.y >> 24) / 255.0;
  arrow(gl_VertexID % (15 * SIDES), middle, normalize(texelFetch(u_slots, ivec2(k, 2), 0).xyz), min(0.85, 3.8 * place.w * u_radius * min(1.5, 1.0 + 0.15 * log2(float(item.y & 0xffffffu)))) * seen);
}`,
  fragment: SOLID,
};

/** Nodes of a 3D lattice: lit spheres, or translucent points for a field. */
export const spheres = {
  vertex: `${COMMON}${COLOUR}${SLOTS}
uniform usampler2D u_list; uniform int u_from;      // pairs (node, number of cells), and the first of this draw
uniform float u_most; uniform bool u_mist; uniform vec4 u_cut; uniform bool u_cutting; uniform vec2 u_depth; uniform vec3 u_stage;
flat out vec4 v_colour; flat out float v_fog; flat out float v_size, v_light; out vec2 v_at;
void main() {
  uvec2 item = texelFetch(u_list, texel(u_from + gl_VertexID / 4), 0).xy; int node = int(item.x); vec3 position = nodePosition(node);
  v_colour = colourOf(texelFetch(u_values, texel(node), 0));
  if (u_kind == 3) v_colour.a = 1.0;
  v_light = float(item.y >> 24) / 255.0;
  gl_Position = u_matrix * vec4(position, 1.0);
  float t = clamp(float(item.y & 0xffffffu) / u_most, 0.0, 1.0), radius = u_mist ? 0.72 : 0.12 + 0.34 * pow(t, 0.45);
  float size = max(radius * u_scale / gl_Position.w, 0.9);
  if (u_mist) { float x = texelFetch(u_values, texel(node), 0).x; float t = clamp((x - u_range.x) / max(u_range.y - u_range.x, 1e-30), 0.0, 1.0); v_colour.a = u_blankZero ? (x > 0.0 ? 0.25 + 0.75 * t : 0.0) : 0.02 + 0.5 * pow(t, 1.5); if (u_blankZero && !u_paper) v_colour.rgb = max(v_colour.rgb, texture(u_lut, vec2(0.45, 0.5)).rgb * 0.8); }
  v_fog = clamp((gl_Position.w - u_depth.x) / (u_depth.y - u_depth.x), 0.0, 1.0);
  vec2 corner = cornerOf(gl_VertexID); v_at = corner * (1.0 + 1.0 / size); v_size = size;
  gl_Position.xy += corner * (size + 1.0) * 2.0 / u_viewport * gl_Position.w;
  if (v_colour.a <= 0.0 || (u_cutting && dot(position, u_cut.xyz) > u_cut.w - 0.5)) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}`,
  fragment: `#version 300 es
precision highp float;
flat in vec4 v_colour; flat in float v_fog, v_size, v_light; in vec2 v_at; uniform bool u_mist, u_paper, u_hard; uniform vec3 u_stage; out vec4 result;
void main() {
  float d2 = dot(v_at, v_at);
  if (u_mist) { float a = v_colour.a * exp(-3.0 * d2) * (1.0 - smoothstep(0.8, 1.0, d2)) * (1.0 - 0.6 * v_fog) * 0.42; result = vec4(v_colour.rgb * a, u_paper ? a : 0.0); return; }
  float edge = (1.0 - sqrt(d2)) * v_size, a = clamp(edge + 0.5, 0.0, 1.0);
  if (a <= (u_hard ? 0.5 : 0.02)) discard;
  vec3 normal = vec3(v_at, sqrt(max(0.0, 1.0 - d2))), light = normalize(vec3(-0.45, 0.6, 0.66));
  float diffuse = max(0.0, dot(normal, light)), shine = pow(max(0.0, dot(reflect(-light, normal), vec3(0.0, 0.0, 1.0))), 24.0);
  vec3 lit = v_colour.rgb * (u_paper ? 0.55 + 0.55 * diffuse : 0.46 + 0.85 * diffuse) * mix(u_paper ? 0.62 : 0.5, 1.0, v_light) + vec3(0.22) * shine * v_light;
  result = vec4(mix(lit, u_stage, (u_paper ? 0.62 : 0.72) * v_fog * v_fog), a);
}`,
};

/** Where cells of a 3D lattice rest or are balanced: grey balls between the arrows, larger with more cells. */
export const balls = {
  vertex: `${COMMON}
uniform sampler2D u_moves; uniform int u_first, u_from; uniform float u_most, u_block, u_scale; uniform mat4 u_matrix; uniform vec2 u_viewport, u_depth; uniform vec3 u_grey;
flat out vec4 v_colour; flat out float v_fog, v_size, v_light; out vec2 v_at;
void main() {
  int one = u_first + u_from + gl_VertexID / 4; vec4 at = texelFetch(u_moves, texel(2 * one), 0); float n = texelFetch(u_moves, texel(2 * one + 1), 0).w;
  v_colour = vec4(u_grey, 1.0); v_light = at.w; gl_Position = u_matrix * vec4(at.xyz, 1.0);
  v_size = max(u_block * (0.08 + 0.24 * pow(clamp(n / u_most, 0.0, 1.0), 0.45)) * u_scale / gl_Position.w, 0.9);
  v_fog = clamp((gl_Position.w - u_depth.x) / (u_depth.y - u_depth.x), 0.0, 1.0);
  vec2 corner = cornerOf(gl_VertexID); v_at = corner * (1.0 + 1.0 / v_size); gl_Position.xy += corner * (v_size + 1.0) * 2.0 / u_viewport * gl_Position.w;
}`,
  fragment: spheres.fragment,
};

/** A plane through a 3D lattice, coloured like the mode. */
export const slice = {
  vertex: `${COMMON}
uniform mat4 u_matrix; uniform int u_axis; uniform float u_at; out vec3 v_world;
void main() {
  vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); vec3 size = vec3(u_dims);
  vec3 w = u_axis == 0 ? vec3(u_at, p * size.yz - 0.5) : u_axis == 1 ? vec3(p.x * size.x - 0.5, u_at, p.y * size.z - 0.5) : vec3(p * size.xy - 0.5, u_at);
  v_world = w; gl_Position = u_matrix * vec4(w, 1.0);
}`,
  fragment: `${COMMON}${COLOUR}
in vec3 v_world; uniform vec3 u_ground; uniform vec4 u_lineColour; uniform int u_axis; out vec4 result;
void main() {
  ivec3 at = clamp(ivec3(floor(v_world + 0.5)), ivec3(0), u_dims - 1);
  vec4 c = colourOf(texelFetch(u_values, texel((at.x * u_dims.y + at.y) * u_dims.z + at.z), 0));
  vec3 d = 0.5 - abs(v_world - vec3(at)), w = fwidth(v_world); if (u_axis == 0) d.x = 1.0; else if (u_axis == 1) d.y = 1.0; else d.z = 1.0;
  vec3 e = d / max(w, vec3(1e-6)); float line = 1.0 - smoothstep(0.4, 1.2, min(e.x, min(e.y, e.z)));
  result = vec4(mix(mix(u_ground, c.rgb, clamp(c.a, 0.0, 1.0)), u_lineColour.rgb, line * u_lineColour.a), 1.0);
}`,
};

export const lines = {
  vertex: `#version 300 es
precision highp float; layout(location = 0) in vec3 a_position; uniform mat4 u_matrix; uniform vec2 u_depth; out float v_fog;
void main() { gl_Position = u_matrix * vec4(a_position, 1.0); v_fog = clamp((gl_Position.w - u_depth.x) / (u_depth.y - u_depth.x), 0.0, 1.0); }`,
  fragment: `#version 300 es
precision highp float; uniform vec4 u_ink; in float v_fog; out vec4 result; void main() { result = vec4(u_ink.rgb, 1.0) * u_ink.a * (1.0 - 0.7 * v_fog); }`,
};

/** Space across, time running down: rows of a ring texture. */
export const kymograph = {
  vertex: QUAD,
  fragment: `${COMMON}${COLOUR}
uniform vec2 u_corner; uniform float u_unit, u_rowUnit, u_x0, u_row0; uniform int u_rows, u_first, u_capacity; uniform vec3 u_ground, u_stage; uniform bool u_smooth;
out vec4 result;
vec4 at(int x, int row) { return texelFetch(u_values, ivec2(x, row % u_capacity), 0); }
vec3 shade(vec2 pixel) {          // pixels from the upper left corner of the kymograph
  float x = u_x0 + pixel.x * u_unit, row = u_row0 + pixel.y * u_rowUnit;
  if (x < -0.5 || x >= float(u_dims.x) - 0.5) return u_stage;
  int r = int(floor(row)), i = int(floor(x + 0.5));
  if (r < u_first || r >= u_first + u_rows) return u_ground;
  vec4 v = at(i, r);
  if (u_smooth && !(u_kind == 1 && v.x < -1e38)) {
    float fx = x - floor(x), fy = row - 0.5; int a = int(floor(x)), b = int(floor(fy)); fy -= float(b);
    int a0 = clamp(a, 0, u_dims.x - 1), a1 = clamp(a + 1, 0, u_dims.x - 1), b0 = clamp(b, u_first, u_first + u_rows - 1), b1 = clamp(b + 1, u_first, u_first + u_rows - 1);
    vec4 p = at(a0, b0), q = at(a1, b0), s = at(a0, b1), t = at(a1, b1);
    if (min(min(p.x, q.x), min(s.x, t.x)) > -1e38) v = mix(mix(p, q, fx), mix(s, t, fx), fy);
  }
  vec4 c = colourOf(v); if (u_kind == 3 && c.a > 0.0) c.rgb /= u_paper ? c.a : max(c.a, 0.6);
  return mix(u_ground, c.rgb, clamp(c.a, 0.0, 1.0));
}
void main() {
  vec2 p = vec2(gl_FragCoord.x - u_corner.x, u_corner.y - gl_FragCoord.y);
  result = vec4(0.25 * (shade(p + vec2(0.125, 0.375)) + shade(p + vec2(-0.375, 0.125)) + shade(p + vec2(0.375, -0.125)) + shade(p + vec2(-0.125, -0.375))), 1.0);
}`,
};
