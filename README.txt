Files for the object-insertion experiment. Copy them to the directory on the server.

GENERATION (run in [your_venv])
  edit_gen_Kontext_BF16.py      FLUX.1-Kontext, full precision      -> Generated_from_FLUX_BF16
  edit_gen_Qwen_BF16.py         Qwen-Image-Edit-2511, full precision -> Generated_from_QWEN_BF16
  edit_gen_ChronoEdit_BF16.py   ChronoEdit-14B, full precision       -> Generated_from_CHRONO_BF16
  edit_gen_auto.py              Kontext / Qwen / ChronoEdit, 4-bit by default (--model ...)
  edit_gen_auto_ChronoEdit.py   ChronoEdit only, 4-bit or --quant none

EXCLUSION AND EVALUATION (run in [your_venv])
  exclude_originals.py          moves figures whose originals already contain a requested
                                class into "excluded" folders (--dry-run to preview,
                                --restore to undo)
  yolo_detect.py                YOLO on all generated and original images
  yolo_metrics.py               metrics from the detections and the prompt file

AUTOMATION
  run_all_experiments.sh        exclusion -> 3 models -> YOLO, with checks and emails
                                (./run_all_experiments.sh --check first)
  send_email.py                 sends the emails (used by the shell script)
