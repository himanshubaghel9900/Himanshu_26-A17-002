import cv2
import numpy as np
import os
import heapq


# =========================================================
# FOLDERS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FOLDER = os.path.join(BASE_DIR, "input")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# =========================================================
# KEEP LARGEST CONNECTED COMPONENT
# =========================================================

def largest_component(mask):

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        8
    )

    if n <= 1:
        return mask

    largest = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    return np.uint8(
        labels == largest
    ) * 255


# =========================================================
# DETECT ROAD + OBSTACLES
# =========================================================

def get_masks(image, safety_margin=17):

    # -----------------------------------------------------
    # 1. DETECT ROAD
    # -----------------------------------------------------

    blur = cv2.medianBlur(
        image,
        15
    )

    gray_blur = cv2.cvtColor(
        blur,
        cv2.COLOR_BGR2GRAY
    )

    # Grey track
    road_raw = cv2.inRange(
        gray_blur,
        90,
        130
    )

    # Connect broken road regions
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (11, 11)
    )

    road_raw = cv2.morphologyEx(
        road_raw,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    # Keep the main road
    road_mask = largest_component(
        road_raw
    )


    # -----------------------------------------------------
    # 2. DETECT OBSTACLES
    # -----------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


    # -----------------------------------------------------
    # COLOURED OBSTACLES
    # -----------------------------------------------------

    colorful = (
        hsv[:, :, 1] > 55
    ).astype(np.uint8) * 255


    # -----------------------------------------------------
    # DARK POTHOLES / OBJECTS
    # -----------------------------------------------------

    dark = (
        gray < 60
    ).astype(np.uint8) * 255


    # Combine
    obstacles = cv2.bitwise_or(
        colorful,
        dark
    )


    # Only obstacles ON the road
    obstacles = cv2.bitwise_and(
        obstacles,
        road_mask
    )


    # -----------------------------------------------------
    # REMOVE SMALL NOISE
    # -----------------------------------------------------

    small_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    obstacles = cv2.morphologyEx(
        obstacles,
        cv2.MORPH_OPEN,
        small_kernel
    )


    # -----------------------------------------------------
    # REMOVE VERY SMALL OBJECTS
    # -----------------------------------------------------

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        obstacles,
        8
    )

    clean_obstacles = np.zeros_like(
        obstacles
    )

    for i in range(1, n):

        area = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        if area > 80:

            clean_obstacles[
                labels == i
            ] = 255


    # -----------------------------------------------------
    # ADD SAFETY MARGIN
    # -----------------------------------------------------

    safety_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            safety_margin * 2 + 1,
            safety_margin * 2 + 1
        )
    )

    expanded_obstacles = cv2.dilate(
        clean_obstacles,
        safety_kernel,
        iterations=1
    )


    # -----------------------------------------------------
    # CREATE FREE ROAD
    # -----------------------------------------------------

    free_mask = cv2.bitwise_and(
        road_mask,
        cv2.bitwise_not(
            expanded_obstacles
        )
    )


    # Keep largest connected drivable area
    free_mask = largest_component(
        free_mask
    )

    return road_mask, free_mask, clean_obstacles


# =========================================================
# SNAP POINT TO FREE ROAD
# =========================================================

def snap_to_free(
    free_mask,
    point,
    max_radius=100
):

    h, w = free_mask.shape

    x0, y0 = point

    # Already free
    if (
        0 <= x0 < w
        and
        0 <= y0 < h
        and
        free_mask[y0, x0] > 0
    ):
        return point


    # Search around point
    for radius in range(
        1,
        max_radius
    ):

        for angle in np.linspace(
            0,
            2 * np.pi,
            32
        ):

            x = int(
                x0 +
                radius *
                np.cos(angle)
            )

            y = int(
                y0 +
                radius *
                np.sin(angle)
            )

            if (
                0 <= x < w
                and
                0 <= y < h
                and
                free_mask[y, x] > 0
            ):

                return (
                    x,
                    y
                )

    return point


# =========================================================
# FIND CHECKPOINTS AROUND LOOP
# =========================================================

def get_checkpoints(
    road_mask,
    free_mask,
    start,
    number_of_checkpoints=12
):

    ys, xs = np.nonzero(
        road_mask
    )

    if len(xs) == 0:
        return []


    # Road centroid
    cx = xs.mean()
    cy = ys.mean()


    # Angle of every road pixel
    angles = np.arctan2(
        ys - cy,
        xs - cx
    )


    bins = np.linspace(
        -np.pi,
        np.pi,
        number_of_checkpoints + 1
    )


    checkpoints = []


    for i in range(
        number_of_checkpoints
    ):

        mask = (
            (angles >= bins[i])
            &
            (angles < bins[i + 1])
        )

        if np.count_nonzero(mask) == 0:
            continue


        px = int(
            xs[mask].mean()
        )

        py = int(
            ys[mask].mean()
        )


        point = snap_to_free(
            free_mask,
            (
                px,
                py
            )
        )


        checkpoints.append(
            point
        )


    # -----------------------------------------------------
    # Order checkpoints from START
    # -----------------------------------------------------

    start_angle = np.arctan2(
        start[1] - cy,
        start[0] - cx
    )


    checkpoints.sort(
        key=lambda p:
        (
            np.arctan2(
                p[1] - cy,
                p[0] - cx
            )
            -
            start_angle
        ) % (2 * np.pi)
    )


    return checkpoints


# =========================================================
# A* PATH FINDING
# =========================================================

def astar(
    free_mask,
    start,
    goal,
    step=5
):

    h, w = free_mask.shape


    def is_free(point):

        x, y = point

        return (
            0 <= x < w
            and
            0 <= y < h
            and
            free_mask[y, x] > 0
        )


    # 8-direction movement
    moves = [
        (-step, 0),
        (step, 0),
        (0, -step),
        (0, step),

        (-step, -step),
        (-step, step),
        (step, -step),
        (step, step)
    ]


    def heuristic(point):

        return np.hypot(
            point[0] - goal[0],
            point[1] - goal[1]
        )


    open_set = []

    heapq.heappush(
        open_set,
        (
            heuristic(start),
            start
        )
    )


    came_from = {}

    g_score = {
        start: 0
    }

    visited = set()


    while open_set:

        _, current = heapq.heappop(
            open_set
        )


        if current in visited:
            continue

        visited.add(
            current
        )


        # Goal reached
        if (
            np.hypot(
                current[0] - goal[0],
                current[1] - goal[1]
            )
            < step
        ):

            path = [
                current
            ]

            while current in came_from:

                current = came_from[
                    current
                ]

                path.append(
                    current
                )

            return path[::-1]


        # Explore neighbours
        for dx, dy in moves:

            nxt = (
                current[0] + dx,
                current[1] + dy
            )


            if not is_free(nxt):
                continue


            movement_cost = np.hypot(
                dx,
                dy
            )


            new_cost = (
                g_score[current]
                +
                movement_cost
            )


            if (
                nxt not in g_score
                or
                new_cost < g_score[nxt]
            ):

                g_score[nxt] = new_cost

                came_from[nxt] = current


                priority = (
                    new_cost
                    +
                    heuristic(nxt)
                )


                heapq.heappush(
                    open_set,
                    (
                        priority,
                        nxt
                    )
                )


    return None


# =========================================================
# SMOOTH PATH
# =========================================================

def smooth_path(
    path,
    window=9
):

    if path is None:
        return None

    if len(path) < window:
        return path


    result = []


    half = window // 2


    for i in range(
        len(path)
    ):

        start = max(
            0,
            i - half
        )

        end = min(
            len(path),
            i + half + 1
        )


        points = np.array(
            path[start:end],
            dtype=np.float32
        )


        x = int(
            np.mean(
                points[:, 0]
            )
        )

        y = int(
            np.mean(
                points[:, 1]
            )
        )


        result.append(
            (
                x,
                y
            )
        )


    return result


# =========================================================
# DRAW RESULT
# =========================================================

def draw_result(
    image,
    path,
    checkpoints,
    start,
    obstacles
):

    result = image.copy()


    # -----------------------------------------------------
    # Draw obstacles for debugging
    # -----------------------------------------------------

    contours, _ = cv2.findContours(
        obstacles,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    for contour in contours:

        if cv2.contourArea(
            contour
        ) > 80:

            cv2.drawContours(
                result,
                [contour],
                -1,
                (0, 0, 255),
                2
            )


    # -----------------------------------------------------
    # Draw path
    # -----------------------------------------------------

    if path:

        for i in range(
            len(path) - 1
        ):

            cv2.line(
                result,
                path[i],
                path[i + 1],
                (0, 255, 0),
                5,
                cv2.LINE_AA
            )


    # -----------------------------------------------------
    # Draw checkpoints
    # -----------------------------------------------------

    for point in checkpoints:

        cv2.circle(
            result,
            point,
            5,
            (0, 0, 255),
            -1
        )


    # -----------------------------------------------------
    # Draw START
    # -----------------------------------------------------

    cv2.circle(
        result,
        start,
        9,
        (255, 0, 0),
        -1
    )


    return result


# =========================================================
# PROCESS ONE IMAGE
# =========================================================

def process_image(
    filename,
    start_point
):

    input_path = os.path.join(
        INPUT_FOLDER,
        filename
    )


    output_path = os.path.join(
        OUTPUT_FOLDER,
        "path_" + filename
    )


    image = cv2.imread(
        input_path
    )


    if image is None:

        print(
            "Could not read:",
            filename
        )

        return


    print(
        "\nProcessing:",
        filename
    )


    # -----------------------------------------------------
    # DETECT ROAD + OBSTACLES
    # -----------------------------------------------------

    road_mask, free_mask, obstacles = get_masks(
        image,
        safety_margin=17
    )


    # -----------------------------------------------------
    # SNAP START TO ROAD
    # -----------------------------------------------------

    start = snap_to_free(
        free_mask,
        start_point
    )


    # -----------------------------------------------------
    # CREATE CHECKPOINTS
    # -----------------------------------------------------

    checkpoints = get_checkpoints(
        road_mask,
        free_mask,
        start,
        number_of_checkpoints=12
    )


    # -----------------------------------------------------
    # CREATE COMPLETE LOOP
    # -----------------------------------------------------

    waypoints = (
        [start]
        +
        checkpoints
        +
        [start]
    )


    full_path = []


    success = True


    # -----------------------------------------------------
    # A* BETWEEN EVERY CHECKPOINT
    # -----------------------------------------------------

    for i in range(
        len(waypoints) - 1
    ):

        point_a = waypoints[i]
        point_b = waypoints[i + 1]


        leg = astar(
            free_mask,
            point_a,
            point_b,
            step=5
        )


        if leg is None:

            print(
                "Could not find path between:",
                point_a,
                "and",
                point_b
            )

            success = False

            break


        if not full_path:

            full_path.extend(
                leg
            )

        else:

            full_path.extend(
                leg[1:]
            )


    # -----------------------------------------------------
    # SMOOTH PATH
    # -----------------------------------------------------

    if full_path:

        full_path = smooth_path(
            full_path,
            window=9
        )


    # -----------------------------------------------------
    # DRAW
    # -----------------------------------------------------

    result = draw_result(
        image,
        full_path,
        checkpoints,
        start,
        obstacles
    )


    cv2.imwrite(
        output_path,
        result
    )


    print(
        "Saved:",
        output_path
    )

    print(
        "Full lap found:",
        success
    )

    print(
        "Checkpoints:",
        len(checkpoints)
    )


# =========================================================
# START POINTS
# =========================================================

start_points = {

    "1.jpeg": (1033, 664),

    "2.jpeg": (1107, 672),

    "3.jpeg": (915, 672),

    "4.jpeg": (970, 683),

    "5.jpeg": (970, 683),

    "6.jpeg": (915, 536),

    "7.jpeg": (235, 595),

    "8.jpeg": (631, 1000),

    "9.jpeg": (875, 736),

    "10.jpeg": (292, 834)
}


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    if not os.path.exists(
        INPUT_FOLDER
    ):

        print(
            "Input folder does not exist:"
        )

        print(
            INPUT_FOLDER
        )

        exit()


    for filename, start_point in start_points.items():

        input_path = os.path.join(
            INPUT_FOLDER,
            filename
        )


        if not os.path.exists(
            input_path
        ):

            print(
                "Skipping missing file:",
                filename
            )

            continue


        process_image(
            filename,
            start_point
        )


    print(
        "\n================================="
    )

    print(
        "ALL IMAGES PROCESSED"
    )

    print(
        "Check the output folder."
    )

    print(
        "================================="
    )