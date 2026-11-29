//! The plain-language formatters for positions and file sizes.
use super::{coordinate, files::file_size, forms::split_headline, platform_name};

#[test]
fn slice_positions_drop_padding_and_name_units() {
    assert_eq!(
        coordinate("view", 22.5, "degree").as_deref(),
        Some("view = 22.5°")
    );
    assert_eq!(
        coordinate("z", 0.5, "scan_length").as_deref(),
        Some("z = 0.5 scan unit")
    );
    assert_eq!(coordinate("y", -3., "1").as_deref(), Some("y = -3"));
    assert_eq!(coordinate("u", 2., "unspecified").as_deref(), Some("u = 2"));
    // The slice counter already shows an index position.
    assert_eq!(coordinate("view", 4., "index"), None);
}

#[test]
fn file_sizes_read_in_decimal_units() {
    assert_eq!(file_size(1), "1 byte");
    assert_eq!(file_size(8), "8 bytes");
    assert_eq!(file_size(395_264), "395 KB");
    assert_eq!(file_size(1_250_000), "1.2 MB");
    assert_eq!(file_size(100 * 1024 * 1024), "105 MB");
    assert_eq!(file_size(7_600_000_000_000), "7.6 TB");
}

#[test]
fn platforms_read_as_their_makers_name_them() {
    assert_eq!(platform_name("linux x86_64"), "Linux · x86-64");
    assert_eq!(platform_name("linux aarch64"), "Linux · Arm64");
    assert_eq!(platform_name("freebsd riscv64"), "freebsd · riscv64");
}

#[test]
fn a_problem_leads_with_its_first_sentence() {
    assert_eq!(
        split_headline(
            "Copying the helper program on a@b.example failed. Disk quota exceeded. Check ~/.cache/tomojax."
        ),
        (
            "Copying the helper program on a@b.example failed.",
            "Disk quota exceeded. Check ~/.cache/tomojax."
        )
    );
    // Versions, host names and paths do not end a sentence.
    assert_eq!(
        split_headline("TomoJAX 1.0.0rc8 on host.example is too old."),
        ("TomoJAX 1.0.0rc8 on host.example is too old.", "")
    );
    assert_eq!(
        split_headline("Permission denied, please try again."),
        ("Permission denied, please try again.", "")
    );
}
