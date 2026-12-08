
# import os
# import sys

# # FluidSynth DLL 폴더
# FLUIDSYNTH_BIN = r"C:\python\pre_pj_test\tools\fluidsynth\bin"

# # 폴더 존재 여부 확인
# if not os.path.isdir(FLUIDSYNTH_BIN):
#     raise FileNotFoundError(
#         f"FluidSynth 폴더를 찾을 수 없습니다: {FLUIDSYNTH_BIN}"
#     )

# # Windows DLL 검색 경로 등록
# dll_directory = os.add_dll_directory(FLUIDSYNTH_BIN)

# # 기존 PATH에도 추가
# os.environ["PATH"] = (
#     FLUIDSYNTH_BIN + os.pathsep + os.environ["PATH"]
# )

# # DLL 등록 이후 import
# import fluidsynth
# import pygame

# print("FluidSynth 연결 성공!")

import os

path = r"C:\python\pre_pj_test\soundfont\GeneralUser GS v1.472.sf2"

if os.path.exists(path):
    print("SoundFont 파일 확인 성공!")
else:
    print("SoundFont 파일이 없습니다.")