"""GLSL sources for the crow renderer and the compositor."""

CROW_VS = """
#version 330
uniform mat4 u_proj;
in vec3 in_pos;
in vec3 in_nrm;
in vec2 in_uv;
in vec3 in_info;      // bone, material, side
in vec4 i_m0;
in vec4 i_m1;
in vec4 i_m2;
in vec4 i_m3;
in vec4 i_flap;       // shoulder, hand, sweep, tail
in vec4 i_tint;       // body colour the bird emerges from, emerge amount
in vec4 i_extra;      // eye glow, opacity, unused, unused

out vec3 v_pos;
out vec3 v_nrm;
out vec2 v_uv;
flat out float v_mat;
out vec4 v_tint;
out vec4 v_extra;

const vec3 SHOULDER = vec3(0.034, 0.028, 0.035);
const vec3 WRIST = vec3(0.235, 0.030, 0.030);
const vec3 TAIL_ROOT = vec3(0.0, 0.006, -0.125);

mat3 rotZ(float a) { float c = cos(a), s = sin(a); return mat3(c, s, 0., -s, c, 0., 0., 0., 1.); }
mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0., -s, 0., 1., 0., s, 0., c); }
mat3 rotX(float a) { float c = cos(a), s = sin(a); return mat3(1., 0., 0., 0., c, s, 0., -s, c); }

void main() {
    vec3 p = in_pos;
    vec3 n = in_nrm;
    int bone = int(in_info.x + 0.5);
    if (bone == 1 || bone == 2) {
        float side = in_info.z >= 0.0 ? 1.0 : -1.0;
        vec3 q = vec3(p.x * side, p.y, p.z);
        vec3 qn = vec3(n.x * side, n.y, n.z);
        if (bone == 2) {
            mat3 r2 = rotZ(i_flap.y) * rotY(i_flap.z);
            q = WRIST + r2 * (q - WRIST);
            qn = r2 * qn;
        }
        mat3 r1 = rotZ(i_flap.x) * rotY(i_flap.z * 0.35);
        q = SHOULDER + r1 * (q - SHOULDER);
        qn = r1 * qn;
        p = vec3(q.x * side, q.y, q.z);
        n = vec3(qn.x * side, qn.y, qn.z);
    } else if (bone == 5) {
        mat3 rt = rotX(i_flap.w);
        p = TAIL_ROOT + rt * (p - TAIL_ROOT);
        n = rt * n;
    }
    mat4 model = mat4(i_m0, i_m1, i_m2, i_m3);
    vec4 world = model * vec4(p, 1.0);
    v_pos = world.xyz;
    v_nrm = normalize(mat3(model) * n);
    v_uv = in_uv;
    v_mat = in_info.y;
    v_tint = i_tint;
    v_extra = i_extra;
    gl_Position = u_proj * world;
}
"""

CROW_FS = """
#version 330
uniform vec3 u_light_dir;
uniform vec3 u_light_col;
uniform vec3 u_sky;
uniform vec3 u_ground;
uniform sampler2D u_env;
uniform vec2 u_res;
uniform float u_sheen;

in vec3 v_pos;
in vec3 v_nrm;
in vec2 v_uv;
flat in float v_mat;
in vec4 v_tint;
in vec4 v_extra;
out vec4 f_color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// Feather silhouette: narrow quill base, broad vane, rounded tip. Primaries
// get the crow's emarginated (narrowed) outer vane that makes the "fingers".
float featherAlpha(vec2 uv, int mat, out float shaft, out float barbs) {
    float u = uv.x;
    float s = uv.y;
    float hw = mix(0.18, 1.0, smoothstep(0.0, 0.22, u));
    float tip = clamp((u - 0.52) / 0.48, 0.0, 1.0);
    hw *= sqrt(max(0.0, 1.0 - tip * tip));
    if (mat == 2) {
        float e = smoothstep(0.42, 0.62, u);
        hw *= s < 0.0 ? mix(1.0, 0.42, e) : mix(1.0, 0.78, e);
    }
    // Ragged vane edge: barbs separate a little.
    float rag = hash(vec2(floor(u * 38.0), sign(s))) * 0.12 + 0.05 * sin(u * 90.0);
    hw *= 1.0 - rag * smoothstep(0.2, 0.9, u);
    float edge = hw - abs(s);
    float aa = max(fwidth(s) * 1.2, 1e-4);
    float alpha = smoothstep(-aa, aa, edge);
    // Downy, semi-transparent base of the vane.
    float down = smoothstep(0.0, 0.25, u);
    alpha *= mix(0.35 + 0.4 * hash(floor(uv * vec2(60.0, 9.0))), 1.0, down);
    shaft = 1.0 - smoothstep(0.0, 0.07, abs(s));
    barbs = 0.5 + 0.5 * sin((u * 70.0 + abs(s) * 26.0) * 3.14159);
    return alpha;
}

void main() {
    int mat = int(v_mat + 0.5);
    float alpha = 1.0;
    float shaft = 0.0;
    float barbs = 0.5;
    vec3 albedo = vec3(0.016, 0.017, 0.022);
    float gloss = 0.85;
    float shine = 36.0;
    vec3 emissive = vec3(0.0);

    vec3 N = normalize(v_nrm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(-v_pos);
    vec3 L = normalize(u_light_dir);

    if (mat == 1 || mat == 2) {
        alpha = featherAlpha(v_uv, mat, shaft, barbs);
        if (alpha < 0.01) discard;
        albedo = mix(albedo, vec3(0.055, 0.056, 0.062), shaft * 0.8);
        // Barbs tilt the micro-normal for anisotropic sheen bands.
        N = normalize(N + (barbs - 0.5) * 0.22 * cross(N, vec3(0.0, 0.0, 1.0)));
        gloss = 0.75;
        shine = 22.0;
    } else if (mat == 3) {
        albedo = vec3(0.028, 0.027, 0.03);
        gloss = 1.0;
        shine = 70.0;
    } else if (mat == 4) {
        albedo = vec3(0.004);
        gloss = 1.6;
        shine = 140.0;
        // Sharingan crow: a red glowing eye on the hero birds.
        emissive = vec3(1.0, 0.04, 0.02) * v_extra.x * 3.0;
    } else {
        // Body plumage: fine scalloped feather texture.
        float scallop = hash(floor(v_uv * vec2(46.0, 30.0)));
        albedo *= 0.8 + 0.45 * scallop;
    }

    float ndl = dot(N, L);
    float diffuse = clamp(ndl * 0.6 + 0.4, 0.0, 1.0);      // wrapped (soft) light
    vec3 hemi = mix(u_ground, u_sky, N.y * 0.5 + 0.5);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), shine) * gloss;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    // Corvid iridescence: blue-violet that shifts to green-blue at grazing.
    vec3 irid = mix(vec3(0.22, 0.30, 0.78), vec3(0.36, 0.22, 0.70), fres);
    irid = mix(irid, vec3(0.15, 0.42, 0.55), clamp(N.x * 0.5 + 0.5, 0.0, 1.0) * 0.35);
    vec2 suv = gl_FragCoord.xy / u_res + N.xy * vec2(0.18, 0.18);
    vec3 env = texture(u_env, clamp(suv, 0.0, 1.0)).rgb;

    vec3 color = albedo * (diffuse * u_light_col + hemi * 0.6);
    color += spec * u_light_col * irid * 0.32 * u_sheen;
    color += env * fres * gloss * 0.16 * mix(vec3(1.0), irid * 1.4, 0.5);
    color += emissive;

    // Birds peel off the body still wearing its colours for a few frames.
    color = mix(color, v_tint.rgb * (0.55 + 0.45 * diffuse), v_tint.a);

    float opacity = v_extra.y * alpha;
    f_color = vec4(color * opacity, opacity);
}
"""

QUAD_VS = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

ACCUM_FS = """
#version 330
uniform sampler2D u_tex;
uniform float u_weight;
in vec2 v_uv;
out vec4 f_color;
void main() { f_color = texture(u_tex, v_uv) * u_weight; }
"""

COMPOSITE_FS = """
#version 330
uniform sampler2D u_cam;       // live frame (BGR)
uniform sampler2D u_plate;     // clean plate (BGR)
uniform sampler2D u_mask;      // r: live person mask, g: dilated mask
uniform float u_live_plate;
uniform vec3 u_plate_gain;
uniform sampler2D u_release;   // seconds at which each pixel turns into crows
uniform sampler2D u_birds;     // premultiplied crow + feather layer
uniform sampler2D u_noise;     // tiling noise (r: fbm, g: streaks)
uniform float u_tau;
uniform float u_ink_lead;
uniform float u_grade;
uniform float u_flash;
uniform float u_shake_x;
uniform float u_shake_y;
uniform float u_chroma;
uniform float u_time;
uniform vec2 u_res;
uniform vec4 u_eye[2];         // iris centre px (x, y), iris radius px, enabled
uniform vec4 u_lid[2];         // eye centre px (x, y), half width px, angle
uniform vec2 u_lid_h[2];       // upper, lower lid height px
uniform float u_eye_on;
uniform float u_eye_morph;
uniform float u_eye_spin;
in vec2 v_uv;
out vec4 f_color;

const float PI = 3.14159265;

vec3 cam(vec2 uv) { return texture(u_cam, uv).bgr; }

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// Itachi-style eye pattern. p: iris-normalised coordinates (radius 1).
vec4 sharingan(vec2 p, float morph, float spin) {
    float r = length(p);
    float a = atan(p.y, p.x) + spin;
    vec2 nz = vec2(a * 6.0, r * 30.0);
    float fib = texture(u_noise, vec2(a / (2.0 * PI) * 3.0, r * 0.3)).r;
    vec3 red = mix(vec3(0.95, 0.06, 0.05), vec3(0.45, 0.0, 0.02), smoothstep(0.35, 1.0, r));
    red *= 0.82 + 0.35 * fib;
    float black = smoothstep(0.90, 0.95, r);                       // limbal ring
    // Three tomoe on the inner ring.
    float tomoe = 0.0;
    for (int k = 0; k < 3; k++) {
        float ang = float(k) * 2.0 * PI / 3.0;
        vec2 c = 0.55 * vec2(cos(ang - spin), sin(ang - spin));
        float head = 1.0 - smoothstep(0.13, 0.15, length(p - c));
        float da = mod(a - ang + PI * 0.1, 2.0 * PI);
        float tail = (1.0 - smoothstep(0.0, 0.02 + 0.10 * (1.0 - da / 0.9), abs(r - 0.55 - 0.08 * da)))
                     * step(da, 0.9);
        tomoe = max(tomoe, max(head, tail));
    }
    float ring = 1.0 - smoothstep(0.012, 0.03, abs(r - 0.55));
    float base = max(max(tomoe, ring * 0.85), 1.0 - smoothstep(0.17, 0.20, r));
    // Mangekyo: three swept, pointed pinwheel blades around a red core.
    float blades = 0.0;
    float t = clamp((r - 0.17) / 0.70, 0.0, 1.0);
    float aa = fwidth(a) * 1.5 + 0.012;
    for (int k = 0; k < 3; k++) {
        float ang = float(k) * 2.0 * PI / 3.0;
        float center = ang + 2.3 * t * t + 0.35 * t;
        float halfWidth = 0.66 * pow(sin(PI * pow(t, 0.72)), 0.85) + 0.05 * (1.0 - t);
        float da = abs(mod(a - center + PI, 2.0 * PI) - PI);
        float inside = 1.0 - smoothstep(halfWidth - aa, halfWidth + aa, da);
        inside *= smoothstep(0.16, 0.175, r) * (1.0 - smoothstep(0.86, 0.88, r));
        blades = max(blades, inside);
    }
    float core = 1.0 - smoothstep(0.075, 0.095, r);
    float coreRing = 1.0 - smoothstep(0.012, 0.03, abs(r - 0.21));
    float mange = max(max(blades, core), coreRing);
    float pattern = mix(base, mange, morph);
    vec3 col = mix(red, vec3(0.02, 0.0, 0.0), clamp(pattern + black, 0.0, 1.0));
    float highlight = 1.0 - smoothstep(0.0, 0.16, length(p - vec2(-0.32, -0.36)));
    col += highlight * 0.55;
    return vec4(col, 1.0);
}

void main() {
    vec2 uv = v_uv;
    // Zoom continuously with the shake so there is no one-frame jump.
    uv = (uv - 0.5) * (1.0 - 2.0 * (abs(u_shake_x) + abs(u_shake_y))) + 0.5;
    uv += vec2(u_shake_x, u_shake_y);
    vec2 px = uv * u_res;

    vec3 live = cam(uv);
    vec2 mm = texture(u_mask, uv).rg;
    float m = mm.r;
    vec3 plate = texture(u_plate, uv).bgr;
    if (u_live_plate > 0.5) plate *= u_plate_gain;
    float rel = texture(u_release, uv).r;
    vec4 nz = texture(u_noise, uv * vec2(u_res.x / u_res.y, 1.0) * 2.2);
    float d = rel - u_tau + (nz.r - 0.5) * 0.10;

    // Ink front: the body darkens into crow-black plumage just before it
    // tears into birds, spreading in feathery streaks.
    float ink = clamp(1.0 - d / u_ink_lead, 0.0, 1.0);
    float spread = smoothstep(0.0, 0.25, ink * 1.35 - nz.r * 0.9);
    // Overlapping feather scales (rows offset like real plumage).
    vec2 sp = px / (u_res.y * vec2(0.026, 0.036));
    sp.x += 0.5 * mod(floor(sp.y), 2.0);
    vec2 id = floor(sp);
    vec2 cell = fract(sp) - vec2(0.5, 0.1);
    float scale = length(cell * vec2(1.0, 0.7));
    float scallop = smoothstep(0.42, 0.66, scale);
    float rnd = fract(sin(dot(id, vec2(12.9898, 78.233))) * 43758.5453);
    float sheenv = pow(1.0 - clamp(scale, 0.0, 1.0), 2.5) * (0.4 + 0.6 * rnd);
    vec3 plumage = vec3(0.010, 0.011, 0.016) + live * 0.05;
    plumage += vec3(0.05, 0.065, 0.15) * sheenv * 0.8;
    plumage *= 1.0 - scallop * 0.35;
    vec3 body = mix(live, plumage, spread * 0.96);
    float keep = smoothstep(0.0, 0.12, d);
    // Torn edge: thin bright-dark rim where the tissue breaks apart.
    float rim = (1.0 - smoothstep(0.0, 0.08, abs(d - 0.04))) * smoothstep(0.2, 0.6, m);
    body = mix(body, vec3(0.0), rim * 0.6);
    // Keep the live camera intact until the release front arrives. Remove the
    // person with the conservative mask once, including its uncertain edges.
    float removal = (1.0 - keep) * mm.g;
    vec3 color = u_live_plate > 0.5 ? mix(mix(live, body, m * keep), plate, removal)
                                    : mix(plate, body, m * keep);

    // Sharingan on the real eyes, clipped by the eyelids, with a red bloom.
    if (u_eye_on > 0.001) {
        vec3 glow = vec3(0.0);
        for (int e = 0; e < 2; e++) {
            if (u_eye[e].w < 0.5) continue;
            vec2 rel_e = px - u_eye[e].xy;
            float ir = u_eye[e].z;
            vec2 q = px - u_lid[e].xy;
            float ca = cos(u_lid[e].w), sa = sin(u_lid[e].w);
            vec2 local = vec2(ca * q.x + sa * q.y, -sa * q.x + ca * q.y);
            float xn = clamp(local.x / max(u_lid[e].z, 1.0), -1.0, 1.0);
            float shape = 1.0 - xn * xn;
            float lidMask = smoothstep(-1.2, 1.2, u_lid_h[e].x * shape - (-local.y))
                          * smoothstep(-1.2, 1.2, u_lid_h[e].y * shape - local.y)
                          * step(abs(local.x / max(u_lid[e].z, 1.0)), 1.0);
            float irisMask = 1.0 - smoothstep(ir * 0.96, ir * 1.04, length(rel_e));
            float vis = keep * m;
            vec4 s = sharingan(rel_e / ir, u_eye_morph, u_eye_spin);
            color = mix(color, s.rgb, irisMask * lidMask * u_eye_on * vis);
            // Sclera turns faintly bloodshot.
            float sclera = lidMask * (1.0 - irisMask);
            color = mix(color, color * vec3(1.0, 0.78, 0.78), sclera * u_eye_on * 0.5 * vis);
            float g = exp(-pow(length(rel_e) / (ir * 1.9), 2.0));
            glow += vec3(1.0, 0.05, 0.03) * g * 0.30 * u_eye_on * vis;
        }
        color += glow;
    }

    // Genjutsu grade: cold, desaturated, crushed blacks, crimson vignette.
    float g = u_grade;
    float l = luma(color);
    color = mix(color, vec3(l) * vec3(0.92, 0.97, 1.06), 0.55 * g);
    color = mix(color, pow(max(color, 0.0), vec3(1.35)) * 1.12, g);
    vec2 cv = v_uv - 0.5;
    float vig = smoothstep(0.25, 0.85, length(cv * vec2(1.0, u_res.y / u_res.x) * 1.6));
    color *= 1.0 - vig * 0.55 * g;
    color += vec3(0.07, 0.0, 0.006) * vig * g;

    // Birds and feathers, with a hint of lens chromatic fringing at the burst.
    vec4 birds = texture(u_birds, uv);
    if (u_chroma > 0.0) {
        vec2 dir = (uv - 0.5) * u_chroma;
        birds.r = texture(u_birds, uv + dir).r;
        birds.b = texture(u_birds, uv - dir).b;
    }
    color = color * (1.0 - birds.a) + birds.rgb;

    // Tsukuyomi strobe: negative crimson world, black silhouettes.
    if (u_flash > 0.001) {
        float lf = luma(color);
        vec3 tsuk = mix(vec3(0.72, 0.02, 0.04), vec3(0.0), smoothstep(0.08, 0.55, lf));
        tsuk = mix(tsuk, vec3(0.0), birds.a);
        color = mix(color, tsuk, u_flash);
    }

    // Film grain keeps the CG layer married to webcam noise.
    float grain = fract(sin(dot(px + u_time * 61.0, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    color += grain * 0.022 * g;
    f_color = vec4(clamp(color, 0.0, 1.0).bgr, 1.0);
}
"""
