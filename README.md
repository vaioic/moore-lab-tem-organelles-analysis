# Analysis of organelles in TEM images

The goal of this project is to identify and measure organelles in TEM images. In particular, we are interested in identifying and measuring the size (area) of the mitochondria, Golgi bodies, lysosomes, and endoplasmic reticulum (ER) in each cell. Additionally, we want to know whether individual mitochondria and lysosomes are in contact with the ER.

This project is a collaboration with Alexis Bergsma (Moore Lab).

This repository contains two approaches:

1. **Measuring annotations from QuPath (main workflow).** The images are annotated in QuPath (with help from the SAM plugin), the labels are exported, and a Python script measures the size of each organelle.
2. **Training a model for segmentation (experimental).** A Faster R-CNN model is trained on the QuPath bounding boxes to find organelles automatically, and SAM is used to segment them. This approach is still under development and is not required for the analysis above.

Both approaches use the QuPath installation described below.

## Getting started

### Prerequisites

- [QuPath](https://qupath.github.io/) Version 0.6.0 (although v0.7.0 also works)
   - [QuPath SAM extension](https://github.com/ksugar/qupath-extension-sam) Version 0.8.0 (v0.9.0 also works)
   - [SAM API server](https://github.com/ksugar/samapi) version 0.6.1 (v0.7.1 also works)
- [Python](https://www.python.org/downloads/) version 3.14 or higher
- [uv](https://docs.astral.sh/uv/) (to check if you have it installed, open a terminal and run ``uv --version``)
- [Git](https://git-scm.com/) (needed to install the ``segment-anything`` package)
- (Optional) A CUDA-capable GPU, recommended for the experimental model training

### Installation

#### QuPath

1. Download and install [QuPath](https://github.com/qupath/qupath/releases/tag/v0.7.0)

2. Install the SAM extension:
   1. In QuPath, click on **Extensions** > **Manage extensions**.
   2. In the Extension Manager window, click on **Manage extension catalogs**.
   3. In the Extension Catalog Manager window, copy the following URL in the Catalog URL: ``https://github.com/ksugar/qupath-catalog-ksugar``
   4. Click on **Add**.
   5. Close the Extension Catalog Manager.
   6. In the Extension Manager window, there should now be a section called "QuPath catalog ksugar" (likely at the very bottom).
   7. Click on the green plus icon next to "QuPath SAM extension".
   8. A dialog box should open up. Click on **Install**.
   9. When the installation is complete, check that SAM appears under the **Extensions** menu.

3. Install the SAM API server:
   1. Open a web browser and navigate to https://www.anaconda.com/.
   2. Click on the "Free Download" link at the top of the page.
   3. You will need to sign up for an Anaconda account to download the software. If you don't already have an account, click on the green "Get Started" button.
   4. Click on the **Sign Up with Email** button, then create an account. I suggest using your VAI email.
   5. Check your email for the verification email, then click the **Verify Email** link to complete the sign up process.
   6. You may then need to click on the Sign In link and sign into your account.
   7. Finally, under **Miniconda Installers**, click on the green **Download** button.
   8. Run the downloaded installer to install Miniconda on your computer. You can accept the default settings when installing.
   9. After installing Miniconda, run the **Anaconda prompt** program.
   10. Create a new conda environment called ``samapi``. In the Anaconda Prompt window, type in the following command:
       ```
       conda create -n samapi -y python=3.12
       ```
   11. Activate the environment:
       ```
       conda activate samapi
       ```
   12. Install ``samapi``:
       ```
       python -m pip install git+https://github.com/ksugar/samapi.git
       ```
   13. Finally, run the API server:
       ```
       conda activate samapi
       python -m uvicorn samapi.main:app --workers 2
       ```
   14. Wait for the server to start fully. You should see a line that says ``INFO: Application startup complete.`` Leave this window open while you are using QuPath.
   15. To shut the server down, make sure the Anaconda Prompt window is selected, then press **CTRL+C** twice to stop the processes. You can then close the window.

#### Python code

1. Download or clone the GitHub repository
   ```bash
   git clone git@github.com:vaioic/moore-lab-tem-organelles-analysis.git
   cd moore-lab-tem-organelles-analysis
   ```

2. Sync the environment (this will set up the virtual environment and install the dependencies)
   ```bash
   uv sync
   ```

#### SAM model weights (only for the experimental model-training workflow)

The ``segment_organelles`` script uses the SAM ViT-H model. Download the [model weights](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) (about 2.5 GB) and save the file as ``sam_checkpoints/sam_vit_h_4b8939.pth`` in the repository folder.

## Measuring annotations from QuPath

### Annotating the images

1. Create a QuPath project, then add the images to analyze. I suggest creating a new project for each cell and only adding images from each cell.

2. Once the images are added, click on the **Annotations** tab. You will need to create the classes below. To simplify the creation of the classes, you can run the [import_classes](QuPath%20scripts/import_classes.groovy) script:
   1. Open the Script Editor: **Automate** > **Script Editor**
   2. Either open the [import_classes](QuPath%20scripts/import_classes.groovy) script or copy and paste it in the editor window.
   3. Click on "Run"

3. If you prefer to add the classes manually, remove all default annotations and create the following (spelling is critical):
   - Mitochondria
   - Golgi body
   - Cell
   - Lysosome
   - Secondary Lysosome
   - ER
   - Autophagosome
   - MVB
   - Vacuole
   - ILV
   - Unsure

   Note: ILV stands for intraluminal vesicle.

4. In each image, organelles can be pre-segmented using SAM:
   1. Use the **Rectangle** tool (R key) to draw a rectangle around each organelle of interest.
   2. Open the SAM API window.
   3. Select the rectangles in the **Annotation list**, then click on **Run for selected**.

5. Edit the annotations manually as necessary. Each annotation should also be labeled by their appropriate class by selecting the annotation, then clicking on **Set selected** in the Class list.

### Exporting the labels

1. To export the labels, first open the Script Editor: **Automate** > **Script Editor**.
2. Either open the file [export_masks.groovy](QuPath%20scripts/export_masks.groovy) or copy and paste it in the editor window.
3. On the bottom right, click on the button with the three vertical dots (**⋮**), then select **Run for project**.
4. In the dialog box, select all images by clicking on the **>>** button.
5. Click **OK**.

The script saves one label image per image, named ``<image name>-labels.tif``, in the ``export`` folder of the QuPath project. The pixel values are the class IDs: 1 = Cell, 2 = Mitochondria, 3 = Golgi body, 4 = Lysosome, 5 = Secondary Lysosome, 6 = ER, 7 = Autophagosome, 8 = MVB, 9 = Vacuole, 10 = ILV, 11 = Unsure, and 100 = Other.

> [!NOTE]
> If you get warning messages such as ``WARN: Unknown Correction value 'Unknown' will be stored as "Other"`` when running the export script, it is likely that there some annotations have not been assigned to a valid class. You can fix this by opening each image and checking that each annotation has been classified accordingly (the SAM generated ROIs will typically be labeled 0, 1, or -1).

### Running the code

The analysis script expects the exported label images to be in a folder structure where the folder names of the cell and the mouse contain their numbers, for example:

```
Mouse194/
└── Cell1/
    └── qupath_194_1/
        └── export/
            ├── 1-labels.tif
            ├── 2-labels.tif
            └── ...
```

The image named ``1`` of each cell is assumed to be the image of the whole cell, which is used to calculate the cell area.

1. Run the script ``analyze_images``, specifying the folder containing the exported labels (the folder is searched recursively) and the output folder:
   ```bash
   uv run python -m analyze_images <input_dir> <output_dir>
   ```

2. The script saves the following files in the output folder:
   - ``data.nc``: All measurements in NetCDF format.
   - ``combined_data.csv``: The same measurements as a table, with one row per organelle. The columns are ``class``, ``class_label``, ``label``, ``area_mu2`` (area in square microns), ``centroid-0``, ``centroid-1``, ``mouse``, ``cell_id`` and ``filepath``.

3. To summarize the results for each cell (the number and total area of the mitochondria, lysosomes, ER and Golgi bodies, and their ratio to the cell area), edit the paths at the bottom of ``analyze_data.py``, then run:
   ```bash
   uv run python analyze_data.py
   ```

## Training a model for segmentation (experimental)

> [!WARNING]
> This workflow is experimental and under active development. The scripts and their options may change, and the results have not been validated.

A Faster R-CNN model can be trained to find organelles using the bounding boxes from your existing annotations. The trained model is then used to find the organelles in new images, and SAM is used to segment each bounding box. The results are saved as GeoJSON files, which can be imported into QuPath and corrected.

The images are expected to be DigitalMicrograph files (``.dm4``). The scripts use relative paths, so run them from the ``scripts`` folder and edit the paths in each script first.

1. **Export the bounding boxes.** In each QuPath project, run the script [export_bounding_boxes.groovy](QuPath%20scripts/export_bounding_boxes.groovy) for the project (as described in [Exporting the labels](#exporting-the-labels)). The script saves ``<image name>_bounding_boxes.csv`` in the ``export`` folder.

2. **Merge the annotations.** Edit ``scripts/clean_data.py`` to list the mouse folders to include, then run it:
   ```bash
   cd scripts
   uv run python clean_data.py
   ```
   The data folder is expected to be organized as ``<root>/<Mouse ID>/<Cell ID>/<image>.dm4``, with the QuPath project in a folder called ``qupath_<mouse ID>_<cell ID>``. The script saves one CSV file per mouse and a combined ``merged.csv`` in the annotations folder.

3. **Train the model.** Edit ``scripts/train_model.py`` (the path to ``merged.csv``, the output folder, the model name and the number of epochs), then run:
   ```bash
   uv run python train_model.py
   ```
   The script saves TensorBoard logs (``runs``), the checkpoints and configuration file (``checkpoints``), and the final model (``model``) in the output folder. To follow the training, run ``uv run tensorboard --logdir <output folder>/runs``.

4. **Segment new images.** Edit ``scripts/segment_organelles.py`` (the images or folder of images, the output folder, and the paths to the model and its configuration file), then run:
   ```bash
   uv run python segment_organelles.py
   ```
   For each image ``<name>.dm4``, the script saves ``<name>_bbox.json`` (the predicted boxes), ``<name>_bbox_geojson.json`` (the boxes as annotations) and ``<name>_annotations.geojson`` (the SAM masks).

## Issues

If you encounter any issues with running the code or have any questions, please create an [Issue](https://github.com/vaioic/moore-lab-tem-organelles-analysis/issues) or send an email to opticalimaging@vai.org. If you are reporting a programmatic bug, please include any error messages to aid with troubleshooting.

## License

This project is licensed under the GPLv3 License. See the [LICENSE](LICENSE) file for details.

## Citing & Acknowledgements

This repository is publicly available for open-source use, but it is developed and maintained by the Optical Imaging Core at the Van Andel Institute. If code from this repository contributed to data used in a publication, abstract, or presentation, please cite and acknowledge our work based on your affiliation:

### For External Users
Please cite this repository and acknowledge the author(s) in your publication's materials, methods, or acknowledgements section:
> "Image analysis pipelines were adapted from open-source tools developed by the Optical Imaging Core at the Van Andel Institute (GitHub:[moore-lab-tem-organelles-analysis](https://github.com/vaioic/moore-lab-tem-organelles-analysis))."

If you require custom adjustments or advanced analysis support, please contact us at opticalimaging@vai.org.

### For Internal Users & Close Collaborators
If you are an internal researcher or an external collaborator working directly with our staff, please include our Research Resource Identifier (RRID) in your materials and methods section:
> "Image analysis and data processing were performed in collaboration with the Optical Imaging Core at the Van Andel Institute (RRID:SCR_021968)."

Please review the Acknowledgement and Authorship Guidelines on [VAI's Core Technology and Services website](https://vanandelinstitute.sharepoint.com/sites/Cores/SitePages/Acknowledgements-and-Authorship.aspx)

### Dependencies

This project relies primarily on the following packages:

- [QuPath](https://qupath.github.io/) and the [QuPath SAM extension](https://github.com/ksugar/qupath-extension-sam)
- [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything)
- PyTorch and torchvision
- scikit-image
- xarray
- hyperspy

**Note:** For the full dependency list and versions, see [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

### Contributors
<a href="https://github.com/vaioic/moore-lab-tem-organelles-analysis/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=vaioic/moore-lab-tem-organelles-analysis" />
</a>

## Changelog

### Unreleased
* [ADDED] Experimental workflow to train a model for segmentation: train a Faster R-CNN model on the QuPath bounding boxes (``scripts/train_model.py``), then find organelles in new images and segment them with SAM (``scripts/segment_organelles.py``). The results are saved as GeoJSON files for import into QuPath.
* [ADDED] QuPath script ``export_bounding_boxes.groovy`` and ``scripts/clean_data.py`` to export and merge the bounding boxes of the annotations.
* [ADDED] ``analyze_images`` now takes the input and output folders as command-line arguments, and saves the measurements as ``data.nc`` and ``combined_data.csv``.
* [CHANGED] The project is now managed with uv (``pyproject.toml`` and ``uv.lock``) and requires Python 3.14 or higher. ``requirements.txt`` is no longer used.