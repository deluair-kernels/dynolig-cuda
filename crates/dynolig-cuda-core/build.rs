fn main() {
    println!("cargo:rerun-if-changed=src/opencl.c");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    if os == "macos" || std::env::var_os("CARGO_FEATURE_OPENCL").is_some() {
        cc::Build::new()
            .file("src/opencl.c")
            .compile("dynolig_opencl");
        if os == "macos" {
            println!("cargo:rustc-link-lib=framework=OpenCL");
        } else {
            println!("cargo:rustc-link-lib=OpenCL");
        }
    }
}
