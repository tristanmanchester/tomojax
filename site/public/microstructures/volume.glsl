// Camera and sample positions in voxels. Solid attenuation is stored as 128.
uniform sampler3D field;
uniform vec2 size;
uniform vec2 angle;
uniform float layer;
uniform float zoom;
uniform float gain;
uniform vec3 pigment;
uniform int mode;
out vec4 fragment;

const float N = 192.;
const float level = 0.5;
float density(vec3 p) {
    return textureLod(field, p/N, 0.).r * (255./128.);
}

// Probe the filtered volume along a cone for soft self-shadowing.
float light(vec3 p, vec3 dir) {
    float depth = 0.;
    for(int i=0; i<6; i++){
        float lod = float(i);
        vec3 q = p + dir * (2. * exp2(lod));
        if(any(lessThan(q,vec3(0))) || any(greaterThan(q,vec3(N,N,layer)))) break;
        depth += textureLod(field,q/N,lod).r;
    }
    return exp(-4.2 * depth);
}

vec3 normal(vec3 p) {
    vec3 e = vec3(1.,0.,0.);
    return normalize(vec3(
        density(p-e.xyy)-density(p+e.xyy),
        density(p-e.yxy)-density(p+e.yxy),
        density(p-e.yyx)-density(p+e.yyx)
    )+vec3(1e-6));
}

vec3 shade(vec3 p, mat3 camera, float dist) {
    vec3 v = camera[2];
    vec3 n = normal(p);
    if(p.z > layer-.01 && layer < N) return vec3(1.,.79,.39);
    if(p.x<.01 || p.x>N-.01) n=vec3(sign(p.x-96.),0,0);
    if(p.y<.01 || p.y>N-.01) n=vec3(0,sign(p.y-96.),0);
    if(p.z<.01 || p.z>N-.01) n=vec3(0,0,sign(p.z-96.));
    vec3 key = camera*normalize(vec3(-.64,.8,.54));
    vec3 rim = camera*normalize(vec3(.78,.32,-.54));
    float ao = light(p,n);
    float lit = light(p+n,key);
    float edge = light(p+n,rim);
    float diffuse = max(dot(n,key),0.)*lit;
    float shine = max(dot(n,normalize(key+v)),0.);
    float fresnel = pow(1.-clamp(dot(n,v),0.,1.),3.);
    vec3 rgb = pigment * (.017 + .18*ao + 1.14*diffuse);
    rgb += vec3(.27,.65,1.) * (max(dot(n,rim),0.)*.87+.66*fresnel)*edge;
    rgb += vec3(1.,.89,.74) * (pow(shine,68.)*.8+pow(shine,12.)*.18)*lit;
    return sqrt(rgb) * exp(-.004*max(0.,dist-88.));
}

void main(){
    vec2 uv = (gl_FragCoord.xy-size*.5)/min(size.x,size.y);
    vec3 bg = mix(vec3(.025,.038,.061),vec3(.092,.14,.19),exp(-7.*dot(uv,uv)));
    vec3 right = vec3(-sin(angle.x),cos(angle.x),0.);
    vec3 eye = vec3(cos(angle.x)*cos(angle.y),sin(angle.x)*cos(angle.y),sin(angle.y));
    mat3 camera = mat3(right,cross(eye,right),eye);
    vec3 origin = vec3(96.) + camera * vec3(uv*338./zoom,192.);
    vec3 dir = -eye;
    vec3 inv = 1./(dir+vec3(1.e-7));
    vec3 a = -origin*inv, b=(vec3(N,N,layer)-origin)*inv;
    vec3 lo=min(a,b), hi=max(a,b);
    float start=max(lo.x,max(lo.y,lo.z)), end=min(hi.x,min(hi.y,hi.z));
    float sum=0.;
    vec3 emission=vec3(0);
    float previous=0.;
    vec3 rgb=bg;
    for(int i=0; i<560; i++){
        float t = start + float(i)*.6;
        if(t>end) break;
        vec3 p = origin + dir*t;
        float value=density(p);
        if(mode==1){
            sum+=value*.6;
        }else if(mode==2){
            float opacity=1.-exp(-.115*value*value);
            float d=clamp((t-64.)/229.,0.,1.);
            vec3 tint=mix(vec3(1.,.18,.025),vec3(.015,.54,1.),smoothstep(.26,.55,d));
            tint=mix(tint,vec3(.23,.044,.66),smoothstep(.53,1.,d));
            emission+=exp(-sum)*opacity*tint;
            sum+=.115*value*value;
            if(sum>5.) break;
        }else if(value>=level){
            if(i>0) p-=dir*(.6*(value-level)/max(value-previous,.0001));
            rgb=shade(p,camera,t);
            break;
        }
        previous=value;
    }
    if(mode==1){
        float x = max(0.,sum*gain*1.35);
        rgb += (1.-bg)*(1.-exp(-x*vec3(.57,1.35,2.4)));
    }
    if(mode==2) rgb+=pow(emission,vec3(.83))*1.28;
    fragment=vec4(rgb,1.);
}
