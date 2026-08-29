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
# DETECT POTHOLES
# =========================================================

def detect_potholes(img, hsv):

    h, w = img.shape[:2]

    # -----------------------------------------------------
    # Detect white/light circular pothole markers
    # -----------------------------------------------------

    lower_white = np.array([
        0,
        0,
        190
    ])

    upper_white = np.array([
        180,
        60,
        255
    ])

    white_mask = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    # Remove small noise
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_OPEN,
        kernel
    )


    # -----------------------------------------------------
    # Blob detector
    # -----------------------------------------------------

    params = cv2.SimpleBlobDetector_Params()

    params.minThreshold = 10
    params.maxThreshold = 255
    params.thresholdStep = 10

    params.filterByColor = True
    params.blobColor = 255

    params.filterByArea = True
    params.minArea = 150
    params.maxArea = 0.02 * h * w

    params.filterByCircularity = True
    params.minCircularity = 0.55

    params.filterByInertia = True
    params.minInertiaRatio = 0.05

    params.filterByConvexity = True
    params.minConvexity = 0.8


    detector = cv2.SimpleBlobDetector_create(
        params
    )

    keypoints = detector.detect(
        white_mask
    )


    # -----------------------------------------------------
    # Find contours
    # -----------------------------------------------------

    contours, _ = cv2.findContours(
        white_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    potholes = []


    for kp in keypoints:

        cx, cy = kp.pt

        best_contour = None


        for contour in contours:

            if cv2.pointPolygonTest(
                contour,
                (cx, cy),
                False
            ) >= 0:

                best_contour = contour
                break


        # -------------------------------------------------
        # Bounding box
        # -------------------------------------------------

        if best_contour is not None:

            bbox = cv2.boundingRect(
                best_contour
            )

        else:

            radius = kp.size / 2.0

            x1 = max(
                0,
                int(cx - radius)
            )

            y1 = max(
                0,
                int(cy - radius)
            )

            x2 = min(
                w - 1,
                int(cx + radius)
            )

            y2 = min(
                h - 1,
                int(cy + radius)
            )

            bbox = (
                x1,
                y1,
                x2 - x1,
                y2 - y1
            )


        potholes.append({
            "bbox": bbox,
            "center": (
                int(cx),
                int(cy)
            )
        })


    return potholes, white_mask


# =========================================================
# DETECT OBSTACLES
# =========================================================

def detect_obstacles(img, hsv):

    h, w = img.shape[:2]

    # -----------------------------------------------------
    # Saturated / coloured pixels
    # -----------------------------------------------------

    lower_color = np.array([
        0,
        80,
        40
    ])

    upper_color = np.array([
        180,
        255,
        255
    ])

    color_mask = cv2.inRange(
        hsv,
        lower_color,
        upper_color
    )


    # -----------------------------------------------------
    # Clean mask
    # -----------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    color_mask = cv2.morphologyEx(
        color_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    color_mask = cv2.morphologyEx(
        color_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )


    # -----------------------------------------------------
    # Find obstacle contours
    # -----------------------------------------------------

    contours, _ = cv2.findContours(
        color_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    obstacles = []

    min_area = 0.001 * h * w


    for contour in contours:

        area = cv2.contourArea(
            contour
        )

        if area < min_area:
            continue


        x, y, bw, bh = cv2.boundingRect(
            contour
        )


        obstacles.append({
            "bbox": (
                x,
                y,
                bw,
                bh
            ),

            "center": (
                x + bw // 2,
                y + bh // 2
            )
        })


    return obstacles, color_mask


# =========================================================
# DRAW DETECTIONS
# =========================================================

def annotate(
    img,
    obstacles,
    potholes
):

    output = img.copy()


    # -----------------------------------------------------
    # Obstacles
    # GREEN = obstacle
    # -----------------------------------------------------

    for i, obstacle in enumerate(
        obstacles,
        start=1
    ):

        x, y, w, h = obstacle[
            "bbox"
        ]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


        label = (
            f"Obstacle {i}"
        )


        cv2.putText(
            output,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )


    # -----------------------------------------------------
    # Potholes
    # RED = pothole
    # -----------------------------------------------------

    for i, pothole in enumerate(
        potholes,
        start=1
    ):

        x, y, w, h = pothole[
            "bbox"
        ]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )


        label = (
            f"Pothole {i}"
        )


        cv2.putText(
            output,
            label,
            (
                x,
                min(
                    output.shape[0] - 5,
                    y + h + 18
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )


    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    total = (
        len(obstacles)
        +
        len(potholes)
    )


    summary = (
        f"Obstacles: {len(obstacles)}  "
        f"Potholes: {len(potholes)}  "
        f"Total: {total}"
    )


    (tw, th), _ = cv2.getTextSize(
        summary,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        2
    )


    cv2.rectangle(
        output,
        (5, 5),
        (15 + tw, 15 + th + 10),
        (0, 0, 0),
        -1
    )


    cv2.putText(
        output,
        summary,
        (10, 10 + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    return output


# =========================================================
# PROCESS ONE IMAGE
# =========================================================

def process_image(
    input_path,
    output_path
):

    img = cv2.imread(
        input_path
    )


    if img is None:

        print(
            "Could not read:",
            input_path
        )

        return 0, 0


    # Convert BGR → HSV
    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2HSV
    )


    # Detect obstacles
    obstacles, _ = detect_obstacles(
        img,
        hsv
    )


    # Detect potholes
    potholes, _ = detect_potholes(
        img,
        hsv
    )


    # Draw results
    output = annotate(
        img,
        obstacles,
        potholes
    )


    # Save
    cv2.imwrite(
        output_path,
        output
    )


    # Print results
    print(
        f"\n=== {os.path.basename(input_path)} ==="
    )


    for i, obstacle in enumerate(
        obstacles,
        start=1
    ):

        print(
            f"Obstacle {i}: "
            f"bbox={obstacle['bbox']} "
            f"center={obstacle['center']}"
        )


    for i, pothole in enumerate(
        potholes,
        start=1
    ):

        print(
            f"Pothole {i}: "
            f"bbox={pothole['bbox']} "
            f"center={pothole['center']}"
        )


    print(
        f"Total obstacles = {len(obstacles)}"
    )

    print(
        f"Total potholes = {len(potholes)}"
    )


    return (
        len(obstacles),
        len(potholes)
    )


# =========================================================
# PROCESS ALL IMAGES
# =========================================================

def process_folder():

    extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp"
    )


    files = sorted(
        f
        for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(extensions)
    )


    if not files:

        print(
            "No images found in input folder."
        )

        return


    total_obstacles = 0
    total_potholes = 0


    for filename in files:

        input_path = os.path.join(
            INPUT_FOLDER,
            filename
        )


        output_path = os.path.join(
            OUTPUT_FOLDER,
            "detected_" + filename
        )


        obstacles, potholes = process_image(
            input_path,
            output_path
        )


        total_obstacles += obstacles
        total_potholes += potholes


    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print(
        "\n======================================"
    )

    print(
        f"Processed images: {len(files)}"
    )

    print(
        f"Total obstacles: {total_obstacles}"
    )

    print(
        f"Total potholes: {total_potholes}"
    )

    print(
        f"Overall total: "
        f"{total_obstacles + total_potholes}"
    )

    print(
        "======================================"
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    process_folder()