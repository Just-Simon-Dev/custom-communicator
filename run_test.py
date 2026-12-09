from vllm import LLM, SamplingParams

import argparse

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tp", type=int, default=1)

    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp
    )
    params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=256)

    prompts = ["Explain what is PagedAttention in one short sentence."]
    outputs = llm.generate(prompts, params)

    for out in outputs:
        print(out.outputs[0].text)

if __name__ == "__main__":
    main()