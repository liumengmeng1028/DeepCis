import os
import subprocess

hic_files = [
    './resources/data/H1/hic/H1.hic',
    './resources/data/HCT116/hic/HCT116.hic',
    './resources/data/HeLaS3/hic/HeLaS3.hic',
]

resolution = 10000

for hic_file in hic_files:
    cell_type = hic_file.split('/')[4]

    output_dir = f'./resources/output/{cell_type}'
    os.makedirs(output_dir, exist_ok=True)

    output_cool = os.path.join(output_dir, f'{cell_type}_{resolution//1000}kb.cool')

    cmd = [
        'hic2cool', 'convert',
        hic_file,
        output_cool,
        '--resolution', str(resolution)
    ]

    print(f'Converting: {hic_file} -> {output_cool}')
    try:
        subprocess.run(cmd, check=True)
        print(f'Success: {output_cool}\n')
    except subprocess.CalledProcessError as e:
        print(f'Error converting {hic_file}: {e}\n')
