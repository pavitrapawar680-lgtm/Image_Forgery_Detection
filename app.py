import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ImageOps, ImageFilter
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.feature import canny
import io

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Digital Image Forgery Detection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Digital Image Forgery Detection")
st.write(
    "Advanced image analysis using Error Level Analysis, "
    "histograms, edge detection, noise analysis, FFT and forensic graphs."
)

st.sidebar.title("⚙️ Analysis Settings")

quality = st.sidebar.slider("JPEG Compression Quality", 50, 95, 90)
contrast = st.sidebar.slider("ELA Contrast", 1, 20, 10)
threshold = st.sidebar.slider("Highlight Threshold", 10, 100, 30)
block_size = st.sidebar.select_slider(
    "Block Size (graphs)", options=[8, 16, 32, 64], value=16
)

st.sidebar.info(
    "Adjust the settings and upload an image "
    "to perform forensic analysis."
)


# ==========================================
# DISPLAY HELPERS
# ==========================================

def show_image(img, caption=None, **kwargs):
    """Show an image full-width on both old and new Streamlit versions."""
    try:
        st.image(img, caption=caption, width="stretch", **kwargs)
    except Exception:
        st.image(img, caption=caption, use_container_width=True, **kwargs)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# IMAGE ANALYSIS FUNCTION
# ==========================================

def analyze_image(image, quality, contrast, threshold):

    image = ImageOps.exif_transpose(image).convert("RGB")

    # JPEG compression
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    compressed = Image.open(buffer).convert("RGB")

    # Error Level Analysis
    difference = ImageChops.difference(image, compressed)
    ela = ImageEnhance.Contrast(difference).enhance(contrast)

    diff_array = np.array(difference)
    pixel_values = np.mean(diff_array, axis=2)

    average_difference = float(np.mean(pixel_values))
    maximum_difference = int(np.max(pixel_values))

    # Threshold highlighting
    mask = pixel_values > threshold
    highlighted_percentage = float(np.mean(mask) * 100)

    highlighted = image.copy()
    red_overlay = Image.new("RGB", image.size, (255, 0, 0))
    mask_image = Image.fromarray((mask * 255).astype(np.uint8))
    highlighted.paste(red_overlay, mask=mask_image)

    return (
        image,
        compressed,
        ela,
        highlighted,
        pixel_values,
        average_difference,
        maximum_difference,
        highlighted_percentage
    )


# ==========================================
# COPY-MOVE DETECTION
# ==========================================

def copy_move_detection(image):

    img = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=1500)
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    output = img.copy()

    if descriptors is None or len(keypoints) < 2:
        return output, 0, "Not enough features found."

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(descriptors, descriptors, k=3)

    possible_matches = []

    for group in matches:
        # Each keypoint matches itself first, so drop self-matches
        group = [m for m in group if m.queryIdx != m.trainIdx]

        if len(group) < 2:
            continue

        m, n = group[0], group[1]

        if m.distance < 0.7 * n.distance:
            p1 = np.array(keypoints[m.queryIdx].pt)
            p2 = np.array(keypoints[m.trainIdx].pt)

            # Ignore nearby points
            if np.linalg.norm(p1 - p2) > 30:
                possible_matches.append((p1, p2))

    for p1, p2 in possible_matches:
        x1, y1 = map(int, p1)
        x2, y2 = map(int, p2)

        cv2.circle(output, (x1, y1), 8, (255, 0, 0), 2)
        cv2.circle(output, (x2, y2), 8, (255, 0, 0), 2)
        cv2.line(output, (x1, y1), (x2, y2), (255, 0, 0), 1)

    return output, len(possible_matches), "Analysis completed."


# ==========================================
# RGB HISTOGRAM
# ==========================================

def rgb_histogram(image):

    array = np.array(image)
    fig, ax = plt.subplots(figsize=(9, 4))

    colors = ["red", "green", "blue"]

    for i, color in enumerate(colors):
        hist, bins = np.histogram(array[:, :, i], bins=256, range=(0, 256))
        ax.plot(bins[:-1], hist, color=color, label=color.upper())

    ax.set_title("RGB Color Histogram")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.2)

    return fig


# ==========================================
# EDGE DETECTION
# ==========================================

def edge_detection(image):

    gray = np.array(image.convert("L"), dtype=float) / 255.0

    sobel_x = ndimage.sobel(gray, axis=1)
    sobel_y = ndimage.sobel(gray, axis=0)
    sobel = np.hypot(sobel_x, sobel_y)

    if np.max(sobel) > 0:
        sobel = sobel / np.max(sobel)

    canny_result = canny(gray, sigma=1.0)

    return sobel, canny_result


# ==========================================
# NOISE ANALYSIS
# ==========================================

def noise_analysis(image):

    gray = np.array(image.convert("L"), dtype=float)

    mean_value = float(np.mean(gray))
    standard_deviation = float(np.std(gray))
    variance = float(np.var(gray))

    gray_image = Image.fromarray(gray.astype(np.uint8))
    smooth_image = gray_image.filter(ImageFilter.GaussianBlur(radius=1))
    smooth_array = np.array(smooth_image, dtype=float)

    noise_residual = gray - smooth_array
    noise_level = float(np.std(noise_residual))

    return (
        mean_value,
        standard_deviation,
        variance,
        noise_level,
        noise_residual
    )


# ==========================================
# FFT FREQUENCY ANALYSIS
# ==========================================

def frequency_analysis(image):

    gray = np.array(image.convert("L"), dtype=float)
    fft_result = np.fft.fft2(gray)
    shifted_fft = np.fft.fftshift(fft_result)
    magnitude = np.log1p(np.abs(shifted_fft))

    return magnitude


# ==========================================
# IMAGE QUALITY ANALYSIS
# ==========================================

def image_quality_analysis(original, compressed):

    original_array = np.array(original, dtype=float)
    compressed_array = np.array(compressed, dtype=float)

    mse = float(np.mean((original_array - compressed_array) ** 2))

    if mse == 0:
        psnr_value = float("inf")
    else:
        psnr_value = float(10 * np.log10((255 ** 2) / mse))

    return mse, psnr_value


# ==========================================
# GRAPH HELPERS
# ==========================================

def block_grid(values, block):
    """Average a 2-D array over square blocks.

    Returns (grid, effective_block). Edge pixels that do not fill a whole
    block are ignored.
    """
    h, w = values.shape
    block = max(1, min(block, h, w))
    gh, gw = h // block, w // block
    trimmed = values[:gh * block, :gw * block]
    grid = trimmed.reshape(gh, block, gw, block).mean(axis=(1, 3))
    return grid, block


def find_outlier_blocks(grid, sigmas=2.0):
    """Mark blocks whose value is more than `sigmas` std above the mean."""
    cutoff = float(grid.mean() + sigmas * grid.std())
    if grid.std() == 0:
        return np.zeros(grid.shape, dtype=bool), cutoff
    return grid > cutoff, cutoff


def radial_profile(magnitude):
    """Azimuthally averaged FFT magnitude from the centre outwards."""
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.hypot(y - cy, x - cx).astype(int)
    sums = np.bincount(r.ravel(), weights=magnitude.ravel())
    counts = np.bincount(r.ravel())
    profile = sums / np.maximum(counts, 1)
    return profile[:max(1, min(cy, cx))]


@st.cache_data(show_spinner=False)
def quality_sweep(file_bytes):
    """Mean ELA difference at JPEG qualities 50-95 (computed on a thumbnail)."""
    image = Image.open(io.BytesIO(file_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((800, 800))

    qualities = list(range(50, 100, 5))
    means = []

    for q in qualities:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=q)
        buffer.seek(0)
        recompressed = Image.open(buffer).convert("RGB")
        diff = np.array(
            ImageChops.difference(image, recompressed), dtype=float
        )
        means.append(float(diff.mean()))

    return qualities, means


# ==========================================
# GRAPH FIGURES
# ==========================================

def ela_heatmap_fig(pixel_values):

    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(pixel_values, cmap="inferno")
    fig.colorbar(im, ax=ax, label="Mean difference (0-255)")
    ax.set_title("ELA Heatmap")
    ax.axis("off")
    fig.tight_layout()
    return fig


def ela_histogram_fig(pixel_values, threshold):

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(pixel_values.ravel(), bins=50, color="#4C72B0")
    ax.set_yscale("log")
    ax.axvline(
        threshold, color="red", linestyle="--",
        label=f"Threshold = {threshold}"
    )
    ax.set_title("ELA Difference Distribution")
    ax.set_xlabel("Mean difference per pixel")
    ax.set_ylabel("Pixel count (log scale)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def ela_profile_fig(pixel_values):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))

    ax1.plot(pixel_values.mean(axis=1), color="#C44E52")
    ax1.set_title("Mean ELA per Row")
    ax1.set_xlabel("Row (y)")
    ax1.set_ylabel("Mean difference")
    ax1.grid(alpha=0.2)

    ax2.plot(pixel_values.mean(axis=0), color="#55A868")
    ax2.set_title("Mean ELA per Column")
    ax2.set_xlabel("Column (x)")
    ax2.set_ylabel("Mean difference")
    ax2.grid(alpha=0.2)

    fig.tight_layout()
    return fig


def block_heatmap_fig(grid, title, cmap="magma", label="Mean value"):

    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(grid, cmap=cmap, interpolation="nearest")
    fig.colorbar(im, ax=ax, label=label)
    ax.set_title(title)
    ax.set_xlabel("Block column")
    ax.set_ylabel("Block row")
    fig.tight_layout()
    return fig


def suspicious_overlay_fig(image, mask, block):

    arr = np.array(image)
    gh, gw = mask.shape
    h2, w2 = gh * block, gw * block

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.imshow(arr[:h2, :w2], extent=(0, w2, h2, 0))

    masked = np.ma.masked_where(~mask, mask.astype(float))
    ax.imshow(
        masked, cmap="Reds", vmin=0, vmax=1, alpha=0.5,
        extent=(0, w2, h2, 0), interpolation="nearest"
    )
    ax.set_title(f"Suspicious Blocks ({int(mask.sum())} flagged)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def quality_sweep_fig(qualities, means, current_quality):

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(qualities, means, marker="o", color="#8172B2")
    ax.axvline(
        current_quality, color="red", linestyle="--",
        label=f"Selected quality = {current_quality}"
    )
    ax.set_title("Mean ELA Difference vs JPEG Quality")
    ax.set_xlabel("JPEG quality")
    ax.set_ylabel("Mean difference")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def channel_ela_fig(original, compressed):

    diff = np.array(ImageChops.difference(original, compressed), dtype=float)
    means = diff.mean(axis=(0, 1))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        ["Red", "Green", "Blue"], means,
        color=["#C44E52", "#55A868", "#4C72B0"]
    )
    ax.bar_label(bars, fmt="%.2f")
    ax.set_title("Mean ELA Difference per Colour Channel")
    ax.set_ylabel("Mean difference")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    return fig


def radial_fft_fig(magnitude):

    profile = radial_profile(magnitude)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(profile, color="#CCB974")
    ax.set_title("Radial FFT Power Spectrum")
    ax.set_xlabel("Distance from centre (spatial frequency)")
    ax.set_ylabel("Mean log magnitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


# ==========================================
# REPORT GENERATION
# ==========================================

def generate_report(
    filename,
    image_format,
    width,
    height,
    quality,
    average_difference,
    maximum_difference,
    highlighted_percentage,
    mean_value,
    standard_deviation,
    variance,
    noise_level,
    mse,
    psnr_value
):

    report = f"""
==========================================
 DIGITAL IMAGE FORGERY ANALYSIS REPORT
==========================================

Image Name: {filename}
Image Format: {image_format}

Image Dimensions:
Width: {width} pixels
Height: {height} pixels

------------------------------------------
 ERROR LEVEL ANALYSIS
------------------------------------------

JPEG Quality: {quality}
Average Pixel Difference: {average_difference:.2f}
Maximum Pixel Difference: {maximum_difference}
Pixels Above Threshold: {highlighted_percentage:.2f}%

------------------------------------------
 IMAGE STATISTICS
------------------------------------------

Mean Intensity: {mean_value:.2f}
Standard Deviation: {standard_deviation:.2f}
Variance: {variance:.2f}
Estimated Noise Residual: {noise_level:.2f}

------------------------------------------
 IMAGE QUALITY ANALYSIS
------------------------------------------

Mean Squared Error (MSE): {mse:.4f}
PSNR: {psnr_value:.2f} dB

------------------------------------------
 ANALYSIS METHODS
------------------------------------------

1. Error Level Analysis
2. RGB Histogram Analysis
3. Sobel Edge Detection
4. Canny Edge Detection
5. Noise Analysis
6. FFT Frequency Analysis
7. MSE and PSNR Analysis
8. Copy-Move Detection (ORB features)
9. Forensic Graphs (ELA heatmap, block analysis,
   quality sweep, channel analysis, noise map,
   radial FFT spectrum)

------------------------------------------
 CONCLUSION
------------------------------------------

This application identifies image characteristics
and potentially unusual regions.

The results do not independently confirm whether
an image is genuine or forged.

Further forensic examination is required.

==========================================
"""

    return report


# ==========================================
# IMAGE UPLOAD
# ==========================================

@st.cache_data(show_spinner=False)
def make_demo_image_bytes():
    """Build a synthetic image with a pasted, never-compressed region.

    The base picture is saved at JPEG quality 70 first, then a foreign
    patch is pasted in and the result is saved again at quality 92, so the
    patch shows up clearly in Error Level Analysis.
    """
    rng = np.random.default_rng(42)
    h, w = 420, 640
    y, x = np.mgrid[0:h, 0:w]

    canvas = np.stack([
        60 + x / w * 140,
        90 + y / h * 120,
        200 - x / w * 90
    ], axis=2)
    canvas += rng.normal(0, 4, canvas.shape)
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)

    cv2.circle(canvas, (150, 200), 70, (230, 200, 60), -1)
    cv2.rectangle(canvas, (260, 80), (420, 220), (200, 70, 70), -1)
    cv2.circle(canvas, (520, 300), 60, (60, 160, 90), -1)

    buffer = io.BytesIO()
    Image.fromarray(canvas).save(buffer, format="JPEG", quality=70)
    buffer.seek(0)
    base = np.array(Image.open(buffer).convert("RGB"))

    # Foreign patch that was never JPEG-compressed
    top, bottom, left, right = 250, 350, 380, 540
    patch = np.full((bottom - top, right - left, 3), 180, dtype=float)
    patch += rng.normal(0, 18, patch.shape)
    patch = np.clip(patch, 0, 255).astype(np.uint8)
    cv2.circle(patch, (80, 50), 30, (250, 120, 40), -1)
    base[top:bottom, left:right] = patch

    out = io.BytesIO()
    Image.fromarray(base).save(out, format="JPEG", quality=92)
    return out.getvalue()


uploaded_file = st.file_uploader(
    "📁 Upload an image",
    type=["jpg", "jpeg", "png"]
)

use_demo = st.checkbox(
    "🧪 Use the built-in demo image (a picture with a pasted region)"
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name
elif use_demo:
    file_bytes = make_demo_image_bytes()
    file_name = "demo_tampered_image.jpg"
else:
    file_bytes = None
    file_name = None

if file_bytes is not None:

    try:

        if uploaded_file is None:
            st.info(
                "Showing the demo image. It contains a region that was "
                "pasted in after the first JPEG save, so look for it in "
                "the graphs. Upload your own image to analyse it instead."
            )

        original = Image.open(io.BytesIO(file_bytes))
        image_format = original.format or "Unknown"
        image_size = len(file_bytes)

        results = analyze_image(original, quality, contrast, threshold)

        (
            original_image,
            compressed_image,
            ela_image,
            highlighted_image,
            pixel_values,
            average_difference,
            maximum_difference,
            highlighted_percentage
        ) = results

        width, height = original_image.size

        sobel, canny_result = edge_detection(original_image)

        (
            mean_value,
            standard_deviation,
            variance,
            noise_level,
            noise_residual
        ) = noise_analysis(original_image)

        fft_image = frequency_analysis(original_image)

        mse, psnr_value = image_quality_analysis(
            original_image, compressed_image
        )

        st.success("Image analysis completed successfully!")

        # ==================================
        # IMAGE INFORMATION
        # ==================================

        st.header("📋 Image Information")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Width", f"{width} px")
        c2.metric("Height", f"{height} px")
        c3.metric("Format", image_format)
        c4.metric("File Size", f"{image_size / 1024:.2f} KB")

        # ==================================
        # MAIN METRICS
        # ==================================

        st.header("📊 Analysis Overview")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ELA Difference", f"{average_difference:.2f}")
        c2.metric("Highlighted Pixels", f"{highlighted_percentage:.2f}%")
        c3.metric("Noise Level", f"{noise_level:.2f}")
        c4.metric("MSE", f"{mse:.2f}")

        # ==================================
        # ANALYSIS TABS
        # ==================================

        (
            tab_ela,
            tab_highlight,
            tab_hist,
            tab_edge,
            tab_noise,
            tab_fft,
            tab_quality,
            tab_graphs,
            tab_copy,
            tab_report
        ) = st.tabs([
            "🖼️ ELA Analysis",
            "🔴 Highlighted Regions",
            "📊 RGB Histogram",
            "📐 Edge Detection",
            "🔬 Noise Analysis",
            "🌐 FFT Analysis",
            "📈 Image Quality",
            "📉 Graphs",
            "🔍 Copy-Move Detection",
            "📄 Final Report"
        ])

        # TAB 1: ELA
        with tab_ela:

            st.subheader("Original Image and ELA Result")

            col1, col2 = st.columns(2)

            with col1:
                show_image(original_image, caption="Original Image")

            with col2:
                show_image(ela_image, caption="ELA Difference Map")

            st.info(
                "Brighter regions show larger compression "
                "differences. This is not proof of forgery."
            )

        # TAB 2: HIGHLIGHTED REGIONS
        with tab_highlight:

            st.subheader("Potentially Unusual Regions")

            show_image(
                highlighted_image,
                caption="Red regions exceed the selected threshold"
            )

            st.metric(
                "Pixels Above Threshold",
                f"{highlighted_percentage:.2f}%"
            )

            st.warning(
                "Natural textures and compression can also "
                "produce highlighted regions."
            )

        # TAB 3: RGB HISTOGRAM
        with tab_hist:

            st.subheader("RGB Histogram Analysis")

            show_fig(rgb_histogram(original_image))

            st.info(
                "The graph shows the distribution of "
                "Red, Green and Blue pixel intensities."
            )

        # TAB 4: EDGE DETECTION
        with tab_edge:

            st.subheader("Sobel and Canny Edge Detection")

            col1, col2 = st.columns(2)

            with col1:
                show_image(
                    sobel,
                    caption="Sobel Edge Detection",
                    clamp=True
                )

            with col2:
                show_image(
                    (canny_result * 255).astype(np.uint8),
                    caption="Canny Edge Detection"
                )

            st.info(
                "Edge detection identifies boundaries and "
                "intensity transitions in the image."
            )

        # TAB 5: NOISE ANALYSIS
        with tab_noise:

            st.subheader("Image Noise Analysis")

            c1, c2, c3 = st.columns(3)
            c1.metric("Mean Intensity", f"{mean_value:.2f}")
            c2.metric("Standard Deviation", f"{standard_deviation:.2f}")
            c3.metric("Variance", f"{variance:.2f}")

            st.metric("Noise Residual", f"{noise_level:.2f}")

            fig, ax = plt.subplots()
            ax.hist(noise_residual.flatten(), bins=50)
            ax.set_title("Noise Residual Distribution")
            ax.set_xlabel("Residual Intensity")
            ax.set_ylabel("Frequency")
            show_fig(fig)

        # TAB 6: FFT
        with tab_fft:

            st.subheader("Frequency Domain Analysis")

            fig, ax = plt.subplots()
            ax.imshow(fft_image, cmap="gray")
            ax.set_title("FFT Frequency Spectrum")
            ax.axis("off")
            show_fig(fig)

            st.info(
                "The FFT displays spatial frequency information "
                "of the image."
            )

        # TAB 7: IMAGE QUALITY
        with tab_quality:

            st.subheader("Image Quality Analysis")

            c1, c2 = st.columns(2)
            c1.metric("Mean Squared Error", f"{mse:.4f}")
            c2.metric("PSNR", f"{psnr_value:.2f} dB")

            col1, col2 = st.columns(2)

            with col1:
                show_image(original_image, caption="Original Image")

            with col2:
                show_image(
                    compressed_image,
                    caption="JPEG Compressed Image"
                )

            st.info(
                "MSE and PSNR measure differences between "
                "the original and compressed images."
            )

        # TAB 8: GRAPHS
        with tab_graphs:

            st.subheader("📉 Forensic Graphs")

            # --- ELA heatmap and distribution ---
            st.markdown("#### Error Level Analysis")

            g1, g2 = st.columns(2)

            with g1:
                show_fig(ela_heatmap_fig(pixel_values))

            with g2:
                show_fig(ela_histogram_fig(pixel_values, threshold))

            st.info(
                "Regions that stand out in the heatmap, or a second "
                "cluster far to the right in the histogram, were "
                "compressed differently from the rest of the image."
            )

            show_fig(ela_profile_fig(pixel_values))

            st.info(
                "Sudden jumps in the row or column profiles can point "
                "to a pasted region."
            )

            # --- Block-wise analysis ---
            st.markdown("#### Block-wise Analysis")

            ela_grid, eff_block = block_grid(pixel_values, block_size)
            outlier_mask, cutoff = find_outlier_blocks(ela_grid)

            m1, m2, m3 = st.columns(3)
            m1.metric("Blocks Analysed", f"{ela_grid.size}")
            m2.metric("Suspicious Blocks", f"{int(outlier_mask.sum())}")
            m3.metric(
                "Suspicious Share",
                f"{outlier_mask.mean() * 100:.2f}%"
            )

            g3, g4 = st.columns(2)

            with g3:
                show_fig(
                    block_heatmap_fig(
                        ela_grid,
                        f"Block ELA Map ({eff_block}x{eff_block} px)",
                        cmap="magma",
                        label="Mean ELA difference"
                    )
                )

            with g4:
                show_fig(
                    suspicious_overlay_fig(
                        original_image, outlier_mask, eff_block
                    )
                )

            st.info(
                f"Blocks are flagged when their mean ELA difference is "
                f"more than 2 standard deviations above the average "
                f"(cut-off {cutoff:.2f}). Natural edges and textures "
                f"are often flagged too."
            )

            # --- Compression behaviour ---
            st.markdown("#### Compression Behaviour")

            g5, g6 = st.columns(2)

            with g5:
                sweep_q, sweep_means = quality_sweep(file_bytes)
                show_fig(quality_sweep_fig(sweep_q, sweep_means, quality))

            with g6:
                show_fig(channel_ela_fig(original_image, compressed_image))

            st.info(
                "The quality sweep is computed on a downscaled copy "
                "for speed. A strongly uneven channel bar can indicate "
                "colour manipulation."
            )

            # --- Noise and frequency ---
            st.markdown("#### Noise and Frequency")

            noise_grid, noise_block = block_grid(
                np.abs(noise_residual), block_size
            )

            g7, g8 = st.columns(2)

            with g7:
                show_fig(
                    block_heatmap_fig(
                        noise_grid,
                        f"Block Noise Map ({noise_block}x{noise_block} px)",
                        cmap="viridis",
                        label="Mean absolute noise residual"
                    )
                )

            with g8:
                show_fig(radial_fft_fig(fft_image))

            st.info(
                "Inconsistent noise levels between blocks can suggest "
                "that parts of the image came from different sources."
            )

            st.warning(
                "These graphs highlight anomalies only. They do not "
                "prove that an image is forged."
            )

        # TAB 9: COPY-MOVE DETECTION
        with tab_copy:

            st.subheader("Copy-Move Forgery Detection")

            cm_result, cm_count, cm_message = copy_move_detection(
                original_image
            )

            show_image(cm_result, caption="Possible duplicated regions")

            st.write("Matching feature pairs:", cm_count)
            st.info(cm_message)

            if cm_count > 0:
                st.warning(
                    "Possible similar regions detected. "
                    "This does not confirm forgery."
                )
            else:
                st.success("No matching regions detected.")

        # TAB 10: REPORT
        with tab_report:

            st.subheader("📄 Digital Image Analysis Report")

            report = generate_report(
                file_name,
                image_format,
                width,
                height,
                quality,
                average_difference,
                maximum_difference,
                highlighted_percentage,
                mean_value,
                standard_deviation,
                variance,
                noise_level,
                mse,
                psnr_value
            )

            st.text(report)

            st.download_button(
                "⬇️ Download Analysis Report",
                data=report,
                file_name="forgery_analysis_report.txt",
                mime="text/plain"
            )

        # ==================================
        # DOWNLOAD RESULTS
        # ==================================

        st.header("⬇️ Download Analysis Results")

        d1, d2, d3 = st.columns(3)

        ela_buffer = io.BytesIO()
        ela_image.save(ela_buffer, format="PNG")

        highlighted_buffer = io.BytesIO()
        highlighted_image.save(highlighted_buffer, format="PNG")

        sobel_buffer = io.BytesIO()
        sobel_image = Image.fromarray((sobel * 255).astype(np.uint8))
        sobel_image.save(sobel_buffer, format="PNG")

        with d1:
            st.download_button(
                "Download ELA Image",
                ela_buffer.getvalue(),
                "ela_result.png",
                "image/png"
            )

        with d2:
            st.download_button(
                "Download Highlighted Image",
                highlighted_buffer.getvalue(),
                "highlighted_result.png",
                "image/png"
            )

        with d3:
            st.download_button(
                "Download Sobel Image",
                sobel_buffer.getvalue(),
                "sobel_result.png",
                "image/png"
            )

    except Exception as e:
        st.error(f"Unable to analyze image: {e}")

else:
    st.info("👆 Upload an image to start the analysis.")

    st.subheader("✨ Project Features")

    a, b, c = st.columns(3)

    a.write("🖼️ **ELA Analysis**")
    a.caption("Identify compression differences.")

    b.write("📊 **Image Processing**")
    b.caption("Histogram, edge and noise analysis.")

    c.write("🌐 **Frequency Analysis**")
    c.caption("Analyze image frequency patterns.")

    d, e, f = st.columns(3)

    d.write("📉 **Forensic Graphs**")
    d.caption("Heatmaps, block maps and spectrum plots.")

    e.write("🔍 **Copy-Move Detection**")
    e.caption("Find duplicated regions with ORB features.")

    f.write("📄 **Reports**")
    f.caption("Download a text report and result images.")

    st.write(
        "Additional features include MSE, PSNR "
        "and downloadable analysis reports."
    )   