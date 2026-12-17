import argparse
from pathlib import Path

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

DEFAULT_MODEL_PATH = r"C:\stop_app\android\app\src\main\assets\best_float32.tflite"


def inspect_tflite(model_path: Path) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"ファイルが見つかりません: {model_path}")

    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"モデル: {model_path}\n")

    print("=== 入力 (Inputs) ===")
    for i, detail in enumerate(input_details):
        print(
            f"[{i}] name={detail['name']} | "
            f"shape={detail['shape'].tolist()} | "
            f"dtype={detail['dtype'].__name__}"
        )

    print("\n=== 出力 (Outputs) ===")
    for i, detail in enumerate(output_details):
        print(
            f"[{i}] name={detail['name']} | "
            f"shape={detail['shape'].tolist()} | "
            f"dtype={detail['dtype'].__name__}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=".tflite の入出力 shape を確認します。")
    parser.add_argument(
        "model_path",
        nargs="?",
        default=DEFAULT_MODEL_PATH,
        help=".tflite ファイルのパス",
    )
    args = parser.parse_args()
    inspect_tflite(Path(args.model_path))


if __name__ == "__main__":
    main()