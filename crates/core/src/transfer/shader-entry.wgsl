@compute @workgroup_size(16,16) fn forward(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let i=id.y*params.width+id.x;
    samples[i]=encode(samples[i]);
}
@compute @workgroup_size(16,16) fn inverse(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let i=id.y*params.width+id.x;
    samples[i]=decode(samples[i]);
}
