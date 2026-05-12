import json
with open('random_reviews.json', 'r') as f:
    reviews_list = json.load(f)
reviews_map = {item['review_id']: item['review_text'] for item in reviews_list}
with open('reviews_lookup_new.json', 'w') as f:
    json.dump(reviews_map, f, indent=4)