# 지능로봇의 이해: 자율주행 로봇 실습 

## drive () `drive()` 함수 사용법
---

학생은 `src/self_driving.py`의 **`drive()` 함수**에 자율주행 알고리즘을 작성합니다. 공통 모듈 `drive_robot_web_lab.py`가 주행 중 이 함수를 반복 호출하고, 반환된 값을 좌우 바퀴 모터에 적용합니다.

```python
def drive(obs: Observation) -> tuple[float, float]:
    # 센서값을 읽고 좌우 바퀴에 줄 토크를 결정합니다.
    return left_torque, right_torque
```

#### 1. 입력값 읽기

| 입력값 | 의미 |
|---|---|
| `obs.time` | 현재 시뮬레이션 시간(초) |
| `obs.lidar` | 오른쪽 −90°부터 왼쪽 +90°까지 10° 간격으로 측정한 거리 19개(m) |
| `obs.lidar_angles_deg` | 각 거리값에 대응하는 방향(°) |

예를 들어 `obs.lidar[0]`은 **오른쪽**, `obs.lidar[9]`는 **정면**, `obs.lidar[18]`은 **왼쪽** 거리입니다. 센서 광선에 물체가 잡히지 않으면 해당 값은 `None`이므로, 거리 비교 전에 확인해야 합니다.

#### 2. 좌우 바퀴 명령 반환하기

반환 순서는 **`(왼쪽 바퀴 토크, 오른쪽 바퀴 토크)`**입니다. 각 값의 범위는 `-1.0`부터 `1.0`까지입니다.

| 반환값 예시 | 동작 |
|---|---|
| `(0.10, 0.10)` | 직진 |
| `(0.05, 0.12)` | 전진하면서 왼쪽으로 회전 |
| `(0.12, 0.05)` | 전진하면서 오른쪽으로 회전 |
| `(-0.08, 0.08)` | 제자리에서 왼쪽으로 회전 |
| `(0.0, 0.0)` | 모터 구동 토크를 0으로 설정. 관성으로 조금 더 움직일 수 있음 |

#### 3. 예제 작성하기

아래 예제는 정면 0.55 m 이내에 물체가 감지되면 왼쪽으로 회전합니다. 그 외에는 반시계 방향 주행에서 왼쪽에 있는 내벽과 약 0.90 m 간격을 유지하도록 조향합니다.

```python
from drive_robot_web_lab import Observation, run


def drive(obs: Observation) -> tuple[float, float]:
    front = obs.lidar[9]
    left  = obs.lidar[18]

    if front is not None and front < 0.55:
        return -0.08, 0.08

    forward = 0.09
    target_distance = 0.90

    if left is None:
        steering = 0.04  # 왼쪽 벽을 찾도록 천천히 좌회전
    else:
        steering = 0.15 * (left - target_distance)

    steering = max(-0.08, min(0.08, steering))
    return forward - steering, forward + steering


if __name__ == "__main__":
    run(drive)
```

왼쪽 벽과의 거리가 목표보다 **멀면 좌회전**, **가까우면 우회전**합니다. 학생은 `forward`, `target_distance`, 조향 비례 계수 `0.15`를 조정하면서 직선과 반원에서의 주행 차이를 비교할 수 있습니다. 


## LiDAR와 카메라 입력
---

학생은 self_driving.py의 drive(obs)를 작성한다. 이 함수는 센서를 읽고 (왼쪽 바퀴 토크, 오른쪽 바퀴 토크)를 반환한다. 각 값의 범위는 −1.0부터 +1.0까지다. 공통 모듈은 시뮬레이션, WebViewer, 기록과 벌점 계산을 담당한다.

| 관측값 | 의미 |
|---|---|
| obs.time | 현재 시뮬레이션 시간(초) |
| obs.lidar | 거리 19개(m). 광선이 물체에 닿지 않으면 None |
| obs.lidar_angles_deg | −90도(오른쪽)부터 +90도(왼쪽)까지 10도 간격 |
| obs.camera_rgb | 전방 카메라의 읽기 전용 uint8 RGB 배열. shape은 (120, 160, 3). 카메라를 켜지 않으면 None |
| obs.camera_time | 영상이 찍힌 시뮬레이션 시간(초). 영상이 없으면 None |

#### 예제 1. LiDAR로 내벽을 따라가기

정면 주변은 obs.lidar[8:11]이고 왼쪽은 obs.lidar[18]이다. 예제는 정면 0.55 m 이내에 물체가 있으면 제자리 좌회전한다. 그 외에는 왼쪽 벽과의 거리가 목표값인 0.90 m보다 크면 왼쪽으로, 작으면 오른쪽으로 조향한다.

#### 예제 2. 카메라로 파란 외벽 확인하기

영상은 [행, 열, 채널] 순서이며 채널 0, 1, 2는 각각 빨강, 초록, 파랑이다. 예제의 blue_fraction()은 영상 중앙 영역에서 파랑 성분이 빨강과 초록보다 강한 픽셀의 비율을 구한다. 그 비율이 15%를 넘으면 전진 토크를 줄인다. 픽셀 비율은 색 단서로 사용하며 거리는 LiDAR에서 읽는다. 영상은 시뮬레이션 시간 기준 약 10 Hz로 갱신되므로 연속 호출에서 같은 프레임을 받을 수 있다.

#### 실행

두 .py 파일을 Dev Container의 src 폴더에 두고 실행한다. VS Code에서 8080 포트를 전달한 뒤 브라우저에서 접속한다.

```bash
cd /home/ros/Workspaces/src
/opt/venv/bin/python self_driving.py --model model/race_stadium.xml --port 8080
```

전방 RGB 영상도 전달받으려면 컨테이너에서 지원하는 오프스크린 OpenGL 백엔드를 지정하고 --camera를 추가한다. 아래는 EGL을 사용할 수 있는 환경의 예다.

```bash
MUJOCO_GL=egl /opt/venv/bin/python self_driving.py \
  --model model/race_stadium.xml --port 8080 --camera
```
