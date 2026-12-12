# Export a reconstruction

To open a saved TomoJAX reconstruction in Fiji, write a TIFF stack. The first
command previews the dimensions, file names, uncompressed size, and available
disk space (integer exports also sample the value range unless `--range` is
given). The second writes the stack. Open `recon.tif` in Fiji and use the slice
slider to move through the volume.

```bash
tomojax export recon.nxs -o recon.tif --dry-run
tomojax export recon.nxs -o recon.tif
```

The CLI prints a summary by default. For scripts, add `--progress json` and
read `info.summary` from the final `result` record.

In Python, pass the destination first. An export writes the selected array
for another application. To reopen the whole result in TomoJAX, use
`tj.save("copy.nxs", recon)`. See [Reopen a saved result](quickstart.md#reopen-a-saved-result).

```python
import tomojax as tj

recon = tj.load_reconstruction("recon.nxs")
receipt = tj.export("detail.ome.tif", recon, crop=(slice(100, 300), None, None))
axes = tj.inspect("detail.ome.tif")["contents"]["volume"]["axes"]
```

In Studio, open the result, choose a format under **Save as**, and for
interchange formats select **Choose destination…** to pick a folder in Studio's
file browser (**Use this folder**). Review the file count, size, and
calibration under **Writes** before selecting **Queue export**. For a native
save, choose **TomoJAX result (.nxs)** and click **Save TomoJAX result**.

## Choose a format

Use the file ending for the application that will read the data. An unrecognized
file ending (such as `slice.png`) is refused with the list of supported endings.
Give a path with no suffix (or ending in `/` when it has no recognized format
suffix, such as `slices/` or `experiment.v1/`) to write one numbered TIFF per
plane. A trailing slash does not override a recognized format suffix (for
example, `demo.zarr/` still selects OME-Zarr and `experiment.tif/` still
selects ImageJ TIFF).

<!-- formats -->
| Destination | Format | What the reader receives |
| --- | --- | --- |
| `.tif`, `.tiff` | ImageJ TIFF | ImageJ reads voxel size, origin and calibrated intensities in classic TIFF. Bio-Formats reads voxel size in both classic TIFF and BigTIFF. |
| `.ome.tif`, `.ome.tiff` | OME-TIFF | Bio-Formats reads all three voxel dimensions. ImageJ and ITK read the in-plane pixel size. |
| Slice directory | TIFF slices | ImageJ, Bio-Formats and ITK read the in-plane pixel size. |
| `.raw` | Raw | The JSON file beside the pixels gives the axis order, units and intensity scale. |
| `.mhd` | MetaImage | ITK and VTK read the voxel spacing and origin. The header gives lengths without a unit. |
| `.am` | AmiraMesh | Bio-Formats reads voxel size and assumes micrometers when the unit is unknown. The bounding box gives the position of the volume. |
| `.h5`, `.hdf5`, `.nxs` | NeXus NXdata | silx reads the physical coordinates and stored voxel values. For integer images, use the recorded offset and scale to recover intensities. |
| `.zarr`, `.ome.zarr` | OME-Zarr 0.5 | ome-zarr-py reads the axis order, voxel size and origin at each resolution. The export record gives the intensity scale. |
<!-- /formats -->

## Choose the planes and values

A volume crop gives the bounds in **z, y, x** order. The Python example above
takes planes 100 through 299 and keeps every row and column. To reduce that
volume by a factor of two along each axis and write a compressed stack, run

```bash
tomojax export recon.nxs -o detail.tif --crop 100:300,:,: --binning 2 --compress
```

Binning averages complete blocks after cropping and places each new voxel at
the center of its block. A crop one plane thick writes a single section.
With `--axis x`, each slice has z rows and y columns. TIFF viewers display
the first dimension as the stack axis, so a different axis can mirror the
display. MetaImage records the directions in the original coordinate system.

Use the default `float32` for quantitative measurements. To fit intensities
into 16 bits, pass `--dtype uint16`. Add `--range LOW HIGH` to map chosen
physical values to 0 and 65535. Without a range, TomoJAX takes the 0.1 and
99.9 percentiles of the finite values sampled from up to 16 evenly spaced
planes after cropping and binning. Supply a range for constant data. For an
8-bit image use `--dtype uint8`, which maps the upper bound to 255.

The export reports how many voxels fell below and above the range. Inside the
range, multiply the stored integer by the scale in the export record and add
the offset to recover the physical value to within half a step. A nonfinite
voxel stops an integer export. A feature mask keeps its labels and grid. To
export a saved mask, run `tomojax export mask.nxs -o mask.tif`. If selecting
the array explicitly, use `--member mask` or its recorded feature name.

### Read a calibrated TIFF in Fiji

ImageJ reads the voxel size, physical origin (for physically calibrated volumes
in native `(z, y, x)` axis order; reoriented exports such as `--axis x` omit
the ImageJ origin fields), and value calibration from a classic ImageJ TIFF.
TomoJAX writes physical lengths in micrometers. For a scan in pixel units, the
export record gives the spacing. TomoJAX switches to BigTIFF when the
uncompressed pixels reach 4 GiB minus 64 MiB, including when you request
compression. Fiji opens BigTIFF through Bio-Formats, which reads the voxel size,
resets the origin to zero and displays stored integers. Choose float32 to read
physical values through either importer.

![Fiji slice of a K11 reconstruction with a 50 µm scale bar and a marked voxel](../images/k11-export.png)

In this crop from K11 scan 52567, 640 pixels at 0.54 micrometers per pixel
span 345.6 micrometers. ImageJ reads the marked voxel in the 16-bit TIFF as
an attenuation of 0.000679 µm⁻¹.

## Projections and sinograms

Pass a scan to export its corrected projections. The crop uses view, detector
row and detector column, in that order. Binning averages neighboring detector
pixels and keeps each view. To follow one detector row through successive
views, stack along the detector's vertical axis with `axis="v"`. Each output
plane is then a sinogram, with one row per selected view.

```python
scan = tj.load("aligned.nxs")
tj.export("projections.h5", scan)
tj.export("sinograms.tif", scan, axis="v", crop=((10, 110), None, None))
```

To select projections from a saved alignment or from a reconstruction saved
with its scan, run

```bash
tomojax export aligned.nxs -o sinograms.h5 --member projections --axis v
```

TIFF, raw, MetaImage and NeXus can carry projection stacks. The record
includes the selected angles, detector calibration, poses and acquisition
positions. Choose NeXus when a viewer needs the measured rotation angles
in degrees. A TIFF viewer treats each row of a sinogram as a sample even
when the angular steps differ.

## HDF5 and OME-Zarr

A NeXus export places the array at `/entry/data/data`. A NeXus viewer finds
the array and its coordinates when you open the file. If another program
expects a particular dataset path, give it after the file name. Choose a new
file name to keep existing datasets. Adding `--force` replaces the entire
file, including its other datasets.

```bash
tomojax export recon.nxs -o 'results.h5::/entry/final_result/attenuation' --compress
```

For NeXus, `--compress` uses gzip with shuffle. With integer export, silx
displays the stored values. To convert a stored value using the NeXus fields,
add the signal's offset and then multiply by its scaling factor.

Install `tomojax[zarr]` to export an OME-Zarr 0.5 directory. Open the directory
in an NGFF reader such as ome-zarr-py. The finest level holds the selected
voxels. Each coarser level averages neighboring pairs along each spatial
axis, updates the voxel centers and drops an unpaired voxel at the far edge.
An axis of length one keeps its coordinate. The pyramid ends when all sides
fit in 256 voxels. A mask has one level so its labels stay intact.
Zstandard compression is on by default.

## Keep the output files together

A TIFF stack holds its own export record. A slice folder has a JSON record
named after the folder. Raw, MetaImage and AmiraMesh exports have a record
named after the primary file, such as `detail.mhd.json`. For MetaImage,
keep the header, raw pixels and JSON together when moving the export.

The CLI and worker require `force` to replace an existing output (`--force` on
the CLI). In Python, `tj.export` has no `force` parameter and replaces an
existing destination automatically, subject to the same ownership and collision
checks. Replacing a TomoJAX export directory replaces everything in it. For
other directories, choose a new destination. If an output would overwrite a file
still in use as an input, choose another path. This check also covers linked
files, including a link inside an export directory. It lasts while a running
operation, open handle, unreleased artifact, or reachable Python result depends
on the input.

## Continue an interrupted export

For TIFF slice folders, raw files, and MetaImage exports from a file with a
stable source identity (virtual or externally backed HDF5 datasets can lack
one), a cancellation or hard kill leaves the hidden `.<destination>.partial`
directory beside the output. Repeat the original request with the same source
file and options to reuse completed slabs, integer range, and clipping counts.
Only one writer can resume that partial export at a time.

A handled write failure (such as a full disk) removes the `.partial` directory
while leaving any previously published output intact, so retrying after fixing
storage starts a fresh export. Replacing or editing the input file, changing the
crop or encoding, or exporting in-memory inputs, single-file TIFF stacks,
AmiraMesh, NeXus, or OME-Zarr also starts from the beginning. A dry run reports
whether the source and format support resuming.
