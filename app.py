from transformers import T5Tokenizer, T5ForConditionalGeneration

model_name = "t5-base"

tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

context = input("Enter context:\n")
question = input("Enter question:\n")

input_text = f"question: {question} context: {context}"

inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs)

answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\nAnswer:", answer)
