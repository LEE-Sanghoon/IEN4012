"""학생 실습: LiDAR로 조향하고 전방 카메라로 외벽 색을 확인한다."""

from drive_robot_web_lab import Observation, run


def blue_fraction(rgb):
    """영상 중앙 영역에서 파란색으로 분류된 픽셀의 비율을 반환한다."""
    height, width = rgb.shape[:2]
    center = rgb[height // 3:2 * height // 3, width // 3:2 * width // 3]
    red, green, blue = center.astype("int16").transpose(2, 0, 1)
    blue_pixels = (blue > 70) & (blue > red + 25) & (blue > green + 25)
    return float(blue_pixels.mean())


def drive(obs: Observation) -> tuple[float, float]:
    """센서 관측값을 바탕으로 (왼쪽 토크, 오른쪽 토크)를 반환한다."""
    # 8~10번은 정면 주변(-10, 0, +10도), 18번은 왼쪽(+90도)이다.
    front = [d for d in obs.lidar[8:11] if d is not None]
    left = obs.lidar[18]
    if front and min(front) < 0.55:
        return -0.08, 0.08

    forward = 0.09
    
    # 파란 외벽이 영상 중앙에 많이 보이면 전진 토크를 줄이는 예제다.
    if obs.camera_rgb is not None and blue_fraction(obs.camera_rgb) > 0.15:
        forward = 0.06

    steering = 0.04 if left is None else 0.15 * (left - 0.90)
    steering = max(-0.08, min(0.08, steering))
    
    return forward - steering, forward + steering


if __name__ == "__main__":
    run(drive)
