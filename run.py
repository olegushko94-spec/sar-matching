from pathlib import Path
import sys,subprocess
root=Path(__file__).resolve().parent
for scene in ['scene_3','scene_3_prior','scene_4']:
    print(scene,flush=True)
    output=subprocess.check_output([sys.executable,str(root/'coverage_test.py')],cwd=root/scene,text=True)
    (root/scene/'stats.txt').write_text(output,encoding='utf-8')
    print(output)
