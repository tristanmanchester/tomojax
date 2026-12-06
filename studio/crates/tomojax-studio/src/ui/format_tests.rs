//! The plain-language formatters for positions and file sizes.
use super::{
    coordinate, count, device_name, files::file_size, forms::split_headline, length, platform_name,
    time_left,
};

#[test]
fn time_left_reads_in_the_largest_whole_unit() {
    assert_eq!(time_left(30.), "30 s");
    assert_eq!(time_left(720.), "12 min");
    assert_eq!(time_left(12_600.), "3.5 h");
    assert_eq!(time_left(116_917.), "32 h");
}

#[test]
fn slice_positions_drop_padding_and_name_units() {
    assert_eq!(
        coordinate("view", 22.5, "degree", 1.).as_deref(),
        Some("view = 22.5°")
    );
    assert_eq!(
        coordinate("z", 0.5, "scan_length", 1.).as_deref(),
        Some("z = 0.5 scan unit")
    );
    assert_eq!(coordinate("y", -3., "1", 1.).as_deref(), Some("y = -3"));
    assert_eq!(
        coordinate("u", 2., "unspecified", 1.).as_deref(),
        Some("u = 2")
    );
    // A position in pixels keeps its unit, short enough to fit a pane's line.
    assert_eq!(
        coordinate("z", 0.5, "pixel", 1.).as_deref(),
        Some("z = 0.5 px")
    );
    // The slice counter already shows an index position.
    assert_eq!(coordinate("view", 4., "index", 1.), None);
    // A position keeps the prefix its pixels read in, wherever the slice is.
    assert_eq!(
        coordinate("z", 0.00027, "mm", 0.00054).as_deref(),
        Some("z = 0.27 µm")
    );
    assert_eq!(
        coordinate("z", 0.146, "mm", 0.00054).as_deref(),
        Some("z = 146 µm")
    );
    assert_eq!(
        coordinate("z", 0., "mm", 0.00054).as_deref(),
        Some("z = 0 µm")
    );
}

#[test]
fn metric_lengths_read_in_a_prefix_people_use() {
    assert_eq!(length(0.00054, "mm"), "0.54 µm");
    assert_eq!(length(0.02, "mm"), "20 µm");
    assert_eq!(length(12., "mm"), "12 mm");
    assert_eq!(length(2500., "mm"), "2.5 m");
    assert_eq!(length(0.0000005, "mm"), "0.5 nm");
    assert_eq!(length(3.5, "pixel"), "3.5 px");
    assert_eq!(length(0.5, "scan_length"), "0.5 scan unit");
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

#[test]
fn devices_read_as_people_name_them() {
    assert_eq!(device_name("cpu:0"), "CPU");
    assert_eq!(device_name("cpu"), "CPU");
    assert_eq!(device_name("cuda:1"), "GPU 1");
    assert_eq!(device_name("gpu"), "GPU");
    assert_eq!(device_name("tpu:0"), "tpu:0");
}

#[test]
fn counts_group_their_thousands() {
    assert_eq!(count(0), "0");
    assert_eq!(count(999), "999");
    assert_eq!(count(1000), "1,000");
    assert_eq!(count(37_636), "37,636");
    assert_eq!(count(18_895_680), "18,895,680");
}
