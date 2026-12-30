import json

with open("data/faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

print("Total FAQs:", len(faqs))
print("First FAQ:", faqs[0])
print("Last FAQ:", faqs[-1])