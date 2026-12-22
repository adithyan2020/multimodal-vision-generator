.PHONY: test ablation train infer serve clean

test:
	PYTHONPATH=src python3 -m unittest discover -s tests -v

ablation:
	PYTHONPATH=src python3 scripts/run_ablation.py --train-samples 128 --test-samples 32 --epochs 12

train:
	PYTHONPATH=src python3 scripts/train.py --epochs 8 --batch-size 32

infer:
	PYTHONPATH=src python3 scripts/infer.py --num-frames 4 --beam-width 3

serve:
	PYTHONPATH=src uvicorn vision_gen.inference.server:app --reload --port 8080

clean:
	rm -rf checkpoints exports artifacts __pycache__
