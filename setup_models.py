"""Fetch what the singer needs and does not ship in this repository:

  our model files   from Hugging Face (HF_REPO below) into models/
  Seed-VC           cloned at the commit we tested into seed-vc/

  python setup_models.py            fetch whatever is missing
  python setup_models.py --check    only say what is missing

server.py and cli.py call ensure() themselves, so the first run fetches everything; this script is for doing it ahead."""
import os, subprocess, sys

D = os.path.dirname(os.path.abspath(__file__))
HF_REPO, HF_REV = "neumosys/neume-singer-flash", "main"
FILES = ["w9/model.pt", "w9/stats.pt", "curve/model_16000.pt"]          # about 250 MB
SEEDVC_URL, SEEDVC_REV = "https://github.com/Plachtaa/seed-vc.git", "51383efd921027683c89e5348211d93ff12ac2a8"


def missing(model_dir=f"{D}/models", seedvc_dir=f"{D}/seed-vc"):
    out = [f for f in FILES if not os.path.exists(f"{model_dir}/{f}")]
    if not os.path.exists(f"{seedvc_dir}/inference.py"): out.append("seed-vc")
    return out


def ensure(model_dir=f"{D}/models", seedvc_dir=f"{D}/seed-vc", say=print):
    need = missing(model_dir, seedvc_dir)
    files = [f for f in need if f != "seed-vc"]
    if files:
        from huggingface_hub import hf_hub_download
        for f in files:
            say(f"Downloading {f} from huggingface.co/{HF_REPO}"); hf_hub_download(HF_REPO, f, revision=HF_REV, local_dir=model_dir)
    if "seed-vc" in need:
        say(f"Cloning Seed-VC into {seedvc_dir}")
        subprocess.run(["git", "clone", "--quiet", SEEDVC_URL, seedvc_dir], check=True); subprocess.run(["git", "-C", seedvc_dir, "checkout", "--quiet", SEEDVC_REV], check=True)
    os.makedirs(f"{model_dir}/voices", exist_ok=True)
    return need


if __name__ == "__main__":
    if "--check" in sys.argv: m = missing(); print("Missing: " + ", ".join(m) if m else "Everything is here.")
    else: print("Fetched: " + ", ".join(n) if (n := ensure()) else "Everything is already here.")
