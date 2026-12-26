python vuze_cuda_render.py "HET_2670.mp4" --stab shake --eye 720 --imu-map="-y,-x,-z" -o "test_1.mp4" --smooth 1.2 --gyro-scale=0.05
python vuze_cuda_render.py "HET_2670.mp4" --stab shake --eye 720 --imu-map="z,-x,-y"  -o "test_2.mp4" --smooth 1.2 --gyro-scale=0.05
python vuze_cuda_render.py "HET_2670.mp4" --stab shake --eye 720 --imu-map="-z,-x,y"  -o "test_3.mp4" --smooth 1.2 --gyro-scale=0.05
python vuze_cuda_render.py "HET_2670.mp4" --stab shake --eye 720 --imu-map="y,-x,z"   -o "test_4.mp4" --smooth 1.2 --gyro-scale=0.05