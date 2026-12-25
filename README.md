# product-photo-search

Find a product from a photo.

## Results

Scores on the 1,500 validation photos (10 product types, 1,000 photos each).

| Model | Accuracy |
|---|---|
| Random guess | 10% |
| KNN on pixels | 84.5% |

KNN is sensitive to the position of the product. When the photos (30 pixels wide)
are moved to the right, its accuracy drops:

| Moved by | Accuracy |
|---|---|
| 0 pixels | 84.5% |
| 2 pixels | 76.5% |
| 4 pixels | 54.9% |
| 6 pixels | 34.7% |
