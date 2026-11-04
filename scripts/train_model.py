from shared.organelle_detector import train_rcnn

train_rcnn(
    "../data/Dataset01/annotations/merged.csv",
    "../models",
    model_name="round1",
    validation_data_path=None,
    num_epochs=15,
)
