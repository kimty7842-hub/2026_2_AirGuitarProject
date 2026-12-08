
import numpy as np
import sounddevice as sd

def guitar_string(freq, duration=3, brightness=0.5):
    sr = 44100

    # 기타 줄의 진동 주기
    N = int(sr / freq)

    # 줄을 튕기는 초기 충격
    buffer = np.random.uniform(-1, 1, N)

    # 진동 시뮬레이션
    output = np.zeros(int(sr * duration))

    for i in range(len(output)):
        output[i] = buffer[i % N]

        # 줄의 진동이 서서히 감쇠
        avg = (
            buffer[i % N]
            + buffer[(i + 1) % N]
        ) / 2

        buffer[i % N] = avg * (0.996 + brightness * 0.003)

    # 부드러운 시작과 종료
    output *= np.linspace(1, 0, len(output))

    # 음량 조절
    output /= np.max(np.abs(output)) + 1e-9

    sd.play(output * 0.8, sr)
    sd.wait()


# 기타 6번 줄 E2
guitar_string(82.41)

# 기타 5번 줄 A2
guitar_string(110.00)

# 기타 4번 줄 D3
guitar_string(146.83)

# 기타 3번 줄 G3
guitar_string(196.00)

# 기타 2번 줄 B3
guitar_string(246.94)

# 기타 1번 줄 E4
guitar_string(329.63)
