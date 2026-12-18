"""
 @author    : Himanshu Mittal
 @contact   : https://www.linkedin.com/in/himanshumittal13/
 @github    : https://github.com/HimanshuMittal01
 @created on: 06-10-2023 21:26:12
"""

import argparse
from pathlib import Path

DEFAULT_MODEL = "TheBloke/Mistral-7B-OpenOrca-GPTQ"
DEFAULT_QUESTION = "A british reporter said that India is a union of religion. Is this statement true?"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask taxtalk a question grounded in the local knowledge base.")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="question to answer")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model name to load")
    parser.add_argument("--output", type=Path, default=Path("output/output.txt"), help="file to write the answer to")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # Imported here so that `--help` works without a GPU or a running Weaviate
    from taxtalk.model import load_model
    from taxtalk.ask import asktaxtalk

    # Load model
    tokenizer, model = load_model(model_name=args.model)

    # Chatbot generates an answer
    answer = asktaxtalk(args.question, tokenizer=tokenizer, model=model)

    # Save and display
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(answer)
    print(answer)


if __name__ == "__main__":
    main()
