
import os
import time
import pygame

# ==========================================
# 1. 기본 경로 및 DLL 설정
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FLUIDSYNTH_BIN = os.path.join(
    BASE_DIR,
    "tools",
    "fluidsynth",
    "bin"
)

DLL_FILE = os.path.join(
    FLUIDSYNTH_BIN,
    "libfluidsynth-3.dll"
)

if not os.path.isfile(DLL_FILE):
    raise FileNotFoundError(
        f"FluidSynth DLL 파일이 없습니다:\n{DLL_FILE}"
    )

# Windows DLL 검색 경로 등록
os.environ["PATH"] = (
    FLUIDSYNTH_BIN
    + os.pathsep
    + os.environ.get("PATH", "")
)

dll_directory = os.add_dll_directory(FLUIDSYNTH_BIN)

# DLL 경로 등록 이후 FluidSynth import
import fluidsynth

print("FluidSynth 연결 성공!")

# ==========================================
# 2. 기본 설정
# ==========================================

SOUNDFONT = os.path.join(
    BASE_DIR,
    "soundfont",
    "GeneralUser GS v1.472.sf2"
)

SAMPLE_RATE = 44100
VOLUME = 0.8
CHANNEL = 0

# SoundFont 파일 확인
if not os.path.isfile(SOUNDFONT):
    raise FileNotFoundError(
        f"SoundFont 파일을 찾을 수 없습니다:\n{SOUNDFONT}"
    )

print("SoundFont 확인 완료")

# ==========================================
# 3. FluidSynth 초기화
# ==========================================

synth = fluidsynth.Synth(
    gain=VOLUME,
    samplerate=SAMPLE_RATE
)

pygame_initialized = False

try:

    # 오디오 출력 시작
    synth.start()

    # SoundFont 불러오기
    sfid = synth.sfload(SOUNDFONT)

    if sfid == -1:
        raise RuntimeError("SoundFont 로딩 실패")

    # 기타 음색 설정
    # 24: Nylon Guitar
    # 25: Steel String Guitar
    GUITAR_PROGRAM = 25

    synth.program_select(
        CHANNEL,
        sfid,
        0,
        GUITAR_PROGRAM
    )

    print("어쿠스틱 기타 사운드 준비 완료")

    # ==========================================
    # 4. 기타 기본 설정
    # ==========================================

    # 6번 줄부터 1번 줄까지
    # E2, A2, D3, G3, B3, E4

    OPEN_STRINGS = [
        40, 45, 50, 55, 59, 64
    ]

    STRING_NAMES = [
        "6번 줄 E",
        "5번 줄 A",
        "4번 줄 D",
        "3번 줄 G",
        "2번 줄 B",
        "1번 줄 E"
    ]

    STRING_KEYS = {
        pygame.K_a: 0,
        pygame.K_s: 1,
        pygame.K_d: 2,
        pygame.K_f: 3,
        pygame.K_g: 4,
        pygame.K_h: 5
    }

    # ==========================================
    # 5. 코드 구성
    # ==========================================

    CHORDS = {
        "C":  [48, 52, 55, 60, 64],
        "G":  [43, 47, 50, 55, 59],
        "Am": [45, 52, 57, 60, 64],
        "F":  [41, 45, 48, 53, 57],
        "D":  [50, 57, 62, 66, 69]
    }

    # ==========================================
    # 6. 연주 기능
    # ==========================================

    active_notes = {}
    next_note_id = 0

    def play_note(note, velocity=100, duration=3.0):
        """기타 음 재생"""

        global next_note_id

        note = max(0, min(127, int(note)))
        velocity = max(1, min(127, int(velocity)))

        synth.noteon(
            CHANNEL,
            note,
            velocity
        )

        note_id = next_note_id
        next_note_id += 1

        active_notes[note_id] = (
            note,
            time.monotonic() + duration
        )

        return note_id

    def stop_note(note):
        """기타 음 종료"""

        synth.noteoff(
            CHANNEL,
            note
        )

    def update_notes():
        """재생 시간이 끝난 음 종료"""

        now = time.monotonic()

        expired = [
            note_id
            for note_id, (_, end_time) in active_notes.items()
            if now >= end_time
        ]

        for note_id in expired:
            note, _ = active_notes.pop(note_id)
            stop_note(note)

    def play_chord(name):
        """코드 스트로크"""

        notes = CHORDS[name]

        print(f"{name} 코드 연주")

        for note in notes:
            play_note(
                note,
                velocity=95,
                duration=3.0
            )

            pygame.time.delay(35)

    # ==========================================
    # 7. 화면 설정
    # ==========================================

    pygame.init()
    pygame_initialized = True

    screen = pygame.display.set_mode((650, 430))

    pygame.display.set_caption(
        "Python Acoustic Guitar"
    )

    font = pygame.font.SysFont(
        "malgungothic",
        23
    )

    clock = pygame.time.Clock()

    selected_string = 0
    fret = 0

    running = True

    # ==========================================
    # 8. 화면 출력
    # ==========================================

    def draw_text(text, x, y):

        surface = font.render(
            text,
            True,
            (240, 240, 240)
        )

        screen.blit(surface, (x, y))

    def draw_screen():

        screen.fill((35, 35, 42))

        draw_text(
            "ACOUSTIC GUITAR",
            190,
            25
        )

        draw_text(
            "선택된 줄: " + STRING_NAMES[selected_string],
            40,
            100
        )

        draw_text(
            f"프렛: {fret}",
            40,
            140
        )

        current_note = (
            OPEN_STRINGS[selected_string] + fret
        )

        draw_text(
            f"현재 음 MIDI: {current_note}",
            40,
            180
        )

        draw_text(
            "개별 줄 연주",
            40,
            240
        )

        draw_text(
            "A S D F G H : 줄 선택",
            40,
            275
        )

        draw_text(
            "SPACE : 줄 튕기기",
            40,
            305
        )

        draw_text(
            "LEFT / RIGHT : 프렛 변경",
            40,
            335
        )

        draw_text(
            "코드 연주",
            370,
            100
        )

        draw_text(
            "1 : C    2 : G",
            370,
            145
        )

        draw_text(
            "3 : Am   4 : F",
            370,
            180
        )

        draw_text(
            "5 : D",
            370,
            215
        )

        draw_text(
            "ESC : 종료",
            40,
            390
        )

        pygame.display.flip()

    # ==========================================
    # 9. 메인 이벤트 루프
    # ==========================================

    while running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:

                # 종료
                if event.key == pygame.K_ESCAPE:
                    running = False

                # 기타 줄 선택
                elif event.key in STRING_KEYS:
                    selected_string = STRING_KEYS[event.key]

                # 프렛 변경
                elif event.key == pygame.K_RIGHT:
                    fret = min(20, fret + 1)

                elif event.key == pygame.K_LEFT:
                    fret = max(0, fret - 1)

                # 기타 줄 튕기기
                elif event.key == pygame.K_SPACE:

                    note = (
                        OPEN_STRINGS[selected_string]
                        + fret
                    )

                    play_note(note)

                    print(
                        STRING_NAMES[selected_string],
                        "프렛:", fret,
                        "음:", note
                    )

                # 코드 연주
                elif event.key == pygame.K_1:
                    play_chord("C")

                elif event.key == pygame.K_2:
                    play_chord("G")

                elif event.key == pygame.K_3:
                    play_chord("Am")

                elif event.key == pygame.K_4:
                    play_chord("F")

                elif event.key == pygame.K_5:
                    play_chord("D")

        # 음 재생 시간 확인
        update_notes()

        # 화면 갱신
        draw_screen()

        clock.tick(60)

finally:

    # ==========================================
    # 10. 프로그램 종료 처리
    # ==========================================

    # 남아 있는 음 종료
    for note, _ in active_notes.values():
        stop_note(note)

    active_notes.clear()

    # FluidSynth 종료
    synth.delete()

    # Pygame 종료
    if pygame_initialized:
        pygame.quit()

    print("기타 프로그램 종료")
