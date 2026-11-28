use super::*;

#[test]
fn uname_names_the_same_platform_as_the_build() {
    let uname = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "Darwin arm64",
        ("macos", arch) => &format!("Darwin {arch}"),
        ("linux", arch) => &format!("Linux {arch}"),
        (os, arch) => &format!("{os} {arch}"),
    };
    assert_eq!(Platform::parse(uname), Some(Platform::native()));
    assert_ne!(
        Platform::parse("Linux riscv64"),
        Some(Platform::native()),
        "a different CPU needs its own worker"
    );
}

#[test]
fn a_linux_worker_beside_the_client_is_used_for_that_platform() {
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("tomojax-worker");
    let linux = dir.path().join("tomojax-worker-linux-aarch64");
    fs::write(&binary, b"client").unwrap();
    fs::write(&linux, b"linux").unwrap();
    assert_eq!(foreign_worker("Linux aarch64", &binary).unwrap(), linux);
}

#[test]
fn a_data_host_without_a_linux_worker_is_refused_by_name() {
    let error =
        foreign_worker("Darwin arm64", Path::new("/nonexistent/tomojax-worker")).unwrap_err();
    assert_eq!(error.status, super::super::Status::Blocked);
    assert!(error.message.contains("Darwin arm64"), "{}", error.message);
}
