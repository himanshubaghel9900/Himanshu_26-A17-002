import cv2
import numpy as np
import os


# =========================================================
# FOLDERS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FOLDER = os.path.join(BASE_DIR, "input")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# =========================================================
# CANNY EDGE DETECTION
# =========================================================

def canny(image):
    """
    Convert image to grayscale, reduce noise,
    and detect edges using Canny.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    return edges


# =========================================================
# REGION OF INTEREST
# =========================================================

def region_of_interest(image):
    """
    Keep the lower part of the image where
    lane markings are normally present.
    """

    height, width = image.shape[:2]

    polygon = np.array([[
        (0, height),
        (width, height),
        (width, int(0.45 * height)),
        (int(0.60 * width), int(0.35 * height)),
        (int(0.40 * width), int(0.35 * height)),
        (0, int(0.45 * height))
    ]])

    mask = np.zeros_like(image)

    cv2.fillPoly(
        mask,
        polygon,
        255
    )

    return cv2.bitwise_and(
        image,
        mask
    )


# =========================================================
# CREATE LANE COORDINATES
# =========================================================

def make_coordinates(
    image,
    line_parameters
):

    slope, intercept = line_parameters

    height, width = image.shape[:2]

    y1 = height
    y2 = int(height * 0.60)

    # Prevent division by zero
    if abs(slope) < 1e-6:
        slope = 1e-6

    x1 = int(
        (y1 - intercept) / slope
    )

    x2 = int(
        (y2 - intercept) / slope
    )

    # Keep coordinates inside image
    x1 = int(
        np.clip(
            x1,
            0,
            width - 1
        )
    )

    x2 = int(
        np.clip(
            x2,
            0,
            width - 1
        )
    )

    return np.array([
        x1,
        y1,
        x2,
        y2
    ])


# =========================================================
# FIND LEFT AND RIGHT LANES
# =========================================================

def average_slope_intercept(
    image,
    lines
):

    left_fit = []
    right_fit = []

    if lines is None:
        return None, None


    for line in lines:

        x1, y1, x2, y2 = line.reshape(4)

        # Ignore vertical lines
        if x1 == x2:
            continue

        parameters = np.polyfit(
            (x1, x2),
            (y1, y2),
            1
        )

        slope, intercept = parameters

        # Ignore nearly horizontal lines
        if abs(slope) < 0.3:
            continue

        # Left lane
        if slope < 0:
            left_fit.append(
                (slope, intercept)
            )

        # Right lane
        else:
            right_fit.append(
                (slope, intercept)
            )


    left_line = None
    right_line = None


    if left_fit:

        left_average = np.average(
            left_fit,
            axis=0
        )

        left_line = make_coordinates(
            image,
            left_average
        )


    if right_fit:

        right_average = np.average(
            right_fit,
            axis=0
        )

        right_line = make_coordinates(
            image,
            right_average
        )


    return left_line, right_line


# =========================================================
# DRAW LANES
# =========================================================

def draw_lane_overlay(
    image,
    left_line,
    right_line
):

    overlay = np.zeros_like(image)


    # -----------------------------------------------------
    # Fill area between lanes
    # -----------------------------------------------------

    if (
        left_line is not None
        and
        right_line is not None
    ):

        lx1, ly1, lx2, ly2 = left_line
        rx1, ry1, rx2, ry2 = right_line

        polygon = np.array([[
            (lx1, ly1),
            (lx2, ly2),
            (rx2, ry2),
            (rx1, ry1)
        ]], dtype=np.int32)


        # Green = drivable area
        cv2.fillPoly(
            overlay,
            polygon,
            (0, 255, 0)
        )


    # -----------------------------------------------------
    # Draw lane boundaries
    # -----------------------------------------------------

    for line in (
        left_line,
        right_line
    ):

        if line is not None:

            x1, y1, x2, y2 = line

            # Red lane boundary
            cv2.line(
                overlay,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                10
            )


    # -----------------------------------------------------
    # Combine original + overlay
    # -----------------------------------------------------

    result = cv2.addWeighted(
        image,
        1.0,
        overlay,
        0.4,
        0
    )

    return result


# =========================================================
# PROCESS ONE IMAGE
# =========================================================

def process_image(image):

    # Step 1: Edge detection
    edges = canny(image)


    # Step 2: Region of interest
    cropped = region_of_interest(
        edges
    )


    # Step 3: Detect straight lines
    lines = cv2.HoughLinesP(
        cropped,
        2,
        np.pi / 180,
        100,
        np.array([]),
        minLineLength=40,
        maxLineGap=5
    )


    # Step 4: Separate left/right lanes
    left_line, right_line = (
        average_slope_intercept(
            image,
            lines
        )
    )


    # Step 5: Draw lanes
    result = draw_lane_overlay(
        image,
        left_line,
        right_line
    )


    return result


# =========================================================
# PROCESS ALL IMAGES
# =========================================================

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
)


def process_folder():

    files = sorted(
        f
        for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(
            VALID_EXTENSIONS
        )
    )


    if not files:

        print(
            "No images found in input folder."
        )

        return


    for filename in files:

        input_path = os.path.join(
            INPUT_FOLDER,
            filename
        )


        image = cv2.imread(
            input_path
        )


        if image is None:

            print(
                "[SKIP] Could not read:",
                filename
            )

            continue


        try:

            result = process_image(
                image
            )

        except Exception as error:

            print(
                "[ERROR]",
                filename,
                ":",
                error
            )

            continue


        # Output filename
        name = os.path.splitext(
            filename
        )[0]

        output_filename = (
            name + "_lanes.jpg"
        )


        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_filename
        )


        cv2.imwrite(
            output_path,
            result
        )


        print(
            "[OK]",
            filename,
            "->",
            output_filename
        )


    print(
        "\nTask 2 completed."
    )

    print(
        "Output folder:",
        OUTPUT_FOLDER
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    process_folder()