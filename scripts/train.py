import os
import torch
import data_setup, engine, model_builder, utils, evaluation, data_leakage

from torchvision import transforms

# Setup directory paths
train_dir = './data/medical-mnist/train'
test_dir = './data/medical-mnist/test'
validation_dir = './data/medical-mnist/val'
images_dir = './images'


def setup_dataset():
    # Setup directories
    print("######## Downloading data ########")
    data_setup.download_kaggle_dataset('andrewmvd/medical-mnist')
    data_setup.walk_through_dir(dir_path='./data')

    # Split dataset
    print("######## Split data ########")
    image_path = './data/medical-mnist'
    data_path = './data'
    total_train_images, total_test_images, total_val_images = data_setup.split_dataset(data_path, image_path, train_ratio=0.7, test_ratio=0.2, val_ratio=0.1, random_seed=42)
    print(f"There are {len(total_train_images)} train images, {len(total_test_images)} test images, and {len(total_val_images)} validation images.")
    data_setup.walk_through_dir(image_path)

     # Clean datasets
    print("######## Clean data ########")
    data_leakage.clean_data()



def train_SimpleCNN():
    # Setup hyperparameters for this model
    NUM_EPOCHS = 15
    BATCH_SIZE = 8
    HIDDEN_UNITS = 16
    LEARNING_RATE = 0.001
    PATIENCE = 3

    # Setup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create DataLoaders with help from data_setup.py
    print("######## Create DataLoaders ########")
    train_dataloader, test_dataloader, validation_dataloader, class_names, train_data = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        validation_dir=validation_dir,
        batch_size=BATCH_SIZE
    )


    print("######## Check transformations on random images from train set ########")
    num_samples_to_show = 3
    original_image_paths, enhanced_image_tensors = \
    train_data._get_random_samples_for_display(num_samples=num_samples_to_show)
    print(f"\nFetched {len(original_image_paths)} random samples for display.")
    # Display the image pairs ---
    utils.display_image_pairs(original_image_paths, enhanced_image_tensors)

    # Create model
    print("######## Create SimpleCNN model ########")
    model_cnn64 = model_builder.SimpleCNN(input_shape=1, 
                                         hidden_units=HIDDEN_UNITS,
                                         output_shape=len(class_names)).to(device)
    
    print(model_cnn64)

    # Setup loss function and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model_cnn64.parameters(), lr=LEARNING_RATE)

    # early stopping patience, how many epochs we want to wait after the
    # last time the validation loss improved before breaking the training loop
    patience = PATIENCE

    print("######## Train SimpleCNN model ########")
    # Start the timer
    from timeit import default_timer as timer
    start_time = timer()

    # Train model_cnn
    model_cnn64_results = engine.train(model=model_cnn64, 
                                   train_dataloader=train_dataloader,
                                   test_dataloader=validation_dataloader,
                                   optimizer=optimizer,
                                   patience=patience,
                                   loss_fn=loss_fn,
                                   epochs=NUM_EPOCHS,
                                   device=device)

    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")

    final_test_loss, final_test_acc = engine.test_step(model=model_cnn64, 
                                                       dataloader=test_dataloader,
                                                       loss_fn=loss_fn,
                                                       device=device
    )
    print(f"Final Test Accuracy: {final_test_acc:.4f}")

    utils.plot_loss_curves(model_cnn64_results, images_dir, 'model_cnn64_loss_curve.png')

    # Confusion matrix for test set
    print("######## Evaluating model ########")
    evaluation.make_confusion_matrix(
        model=model_cnn64,
        dataloader=test_dataloader,
        class_names=class_names,
        device=device,
        save_path=images_dir, 
        filename='model_cnn64_evaluation_matrix.png'
    )

    print("######## Generate saliency maps ########")
    evaluation.generate_saliency_maps(model_cnn64, train_dataloader, class_names, device, images_dir, 'model_cnn64_vanilla_saliency.png')
    evaluation.visualize_all_classes_gradcam(model_cnn64, train_dataloader, class_names, device, images_dir, 'model_cnn64_loss_gradcam_saliency.png')

    print("######## Check class features ########")
    evaluation.visualize_class_features(model_cnn64, train_dataloader, class_names, 0, device, images_dir, 'model_cnn64_features_layer0.png') # layer 0
    evaluation.visualize_class_features(model_cnn64, train_dataloader, class_names, 9, device, images_dir, 'model_cnn64_features_layer9.png') # layer 9

    # Save the model with help from utils.py
    print("######## Saving SimpleCNN model ########")
    utils.save_model(model=model_cnn64,
                    target_dir="models",
                    model_name="simple_cnn_model.pth")


def train_SimpleCNN128():
    # Setup hyperparameters for this model
    NUM_EPOCHS = 25
    BATCH_SIZE = 16
    HIDDEN_UNITS = 64
    LEARNING_RATE = 0.0003
    PATIENCE = 3

    # Setup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create DataLoaders with help from data_setup.py
    print("######## Create DataLoaders ########")
    train_dataloader, test_dataloader, validation_dataloader, class_names, train_data = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        validation_dir=validation_dir,
        batch_size=BATCH_SIZE,
        info='128'
    )


    print("######## Check transformations on random images from train set ########")
    num_samples_to_show = 3
    original_image_paths, enhanced_image_tensors = \
    train_data._get_random_samples_for_display(num_samples=num_samples_to_show)
    print(f"\nFetched {len(original_image_paths)} random samples for display.")
    # Display the image pairs ---
    utils.display_image_pairs(original_image_paths, enhanced_image_tensors)

    # Create model
    print("######## Create SimpleCNN128 model ########")
    model_cnn128 = model_builder.SimpleCNN128(input_shape=1, 
                                         hidden_units=HIDDEN_UNITS,
                                         output_shape=len(class_names)
                                        ).to(device)
    
    print(model_cnn128)

    # Setup loss function and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model_cnn128.parameters(), lr=LEARNING_RATE)

    # early stopping patience, how many epochs we want to wait after the
    # last time the validation loss improved before breaking the training loop
    patience = PATIENCE

    print("######## Train SimpleCNN128 model ########")
    # Start the timer
    from timeit import default_timer as timer
    start_time = timer()

    # Train model_cnn128
    model_cnn128_results = engine.train(model=model_cnn128, 
                                   train_dataloader=train_dataloader,
                                   test_dataloader=validation_dataloader,
                                   optimizer=optimizer,
                                   patience=patience,
                                   loss_fn=loss_fn,
                                   epochs=NUM_EPOCHS,
                                   device=device)

    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")

    final_test_loss, final_test_acc = engine.test_step(model=model_cnn128, 
                                                       dataloader=test_dataloader,
                                                       loss_fn=loss_fn,
                                                       device=device
    )
    print(f"Final Test Accuracy: {final_test_acc:.4f}")

    utils.plot_loss_curves(model_cnn128_results, images_dir, 'model_cnn128_loss_curve.png')

    # Confusion matrix for test set
    print("######## Evaluating model ########")
    evaluation.make_confusion_matrix(
        model=model_cnn128,
        dataloader=test_dataloader,
        class_names=class_names,
        device=device,
        save_path=images_dir, 
        filename='model_cnn128_evaluation_matrix.png'
    )

    print("######## Generate saliency maps ########")
    evaluation.generate_saliency_maps(model_cnn128, train_dataloader, class_names, device, images_dir, 'model_cnn128_vanilla_saliency.png')
    evaluation.visualize_all_classes_gradcam(model_cnn128, train_dataloader, class_names, device, images_dir, 'model_cnn128_loss_gradcam_saliency.png')

    print("######## Check class features ########")
    evaluation.visualize_class_features(model_cnn128, train_dataloader, class_names, 0, device, images_dir, 'model_cnn128_features_layer0.png') # layer 0
    evaluation.visualize_class_features(model_cnn128, train_dataloader, class_names, 9, device, images_dir, 'model_cnn128_features_layer9.png') # layer 9

    # Save the model with help from utils.py
    print("######## Saving SimpleCNN model ########")
    utils.save_model(model=model_cnn128,
                    target_dir="models",
                    model_name="simple_cnn128_model.pth")
    


def train_ResNet18():
    # Setup hyperparameters for this model
    NUM_EPOCHS = 25
    BATCH_SIZE = 16
    # two learning rates for Layer-Specific Learning Rate
    BASE_LR = 0.00001  # very slow for pre-trained middle layers
    HEAD_LR = 0.0005   # faster for new 1-channel conv1 and fc head

    # Setup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create DataLoaders with help from data_setup.py
    print("######## Create DataLoaders ########")
    train_dataloader, test_dataloader, validation_dataloader, class_names, train_data = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        validation_dir=validation_dir,
        batch_size=BATCH_SIZE,
        info='ResNet18'
    )

    print("######## Check transformations on random images from train set ########")
    num_samples_to_show = 3
    original_image_paths, enhanced_image_tensors = \
    train_data._get_random_samples_for_display(num_samples=num_samples_to_show)
    print(f"\nFetched {len(original_image_paths)} random samples for display.")
    # Display the image pairs ---
    utils.display_image_pairs(original_image_paths, enhanced_image_tensors)

    # Create model
    print("######## Fetch ResNet18 model ########")
    resnnet18_model = model_builder.get_resnet18(output_shape=len(class_names), pretrained=True).to(device)
    print(resnnet18_model)

    print(f"Is conv1 trainable? {resnnet18_model.conv1.weight.requires_grad}")
    print(f"Is layer4 trainable? {resnnet18_model.layer4[0].conv1.weight.requires_grad}")

    # Setup loss function and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()

    params_to_optimize = [
    # New 1-channel input layer, large adjustments to its weights
    {'params': resnnet18_model.conv1.parameters(), 'lr': HEAD_LR},
    # The pre-trained backbone (layer1 through layer4), 
    # tells the pre-trained middle layers to make tiny, microscopic adjustments
    # not to lose the complex patterns (like textures and shapes)
    {'params': resnnet18_model.layer1.parameters(), 'lr': BASE_LR},
    {'params': resnnet18_model.layer2.parameters(), 'lr': BASE_LR},
    {'params': resnnet18_model.layer3.parameters(), 'lr': BASE_LR},
    {'params': resnnet18_model.layer4.parameters(), 'lr': BASE_LR},
    # The new classification head, large adjustments to its weights
    {'params': resnnet18_model.fc.parameters(), 'lr': HEAD_LR}
    ]
    optimizer = torch.optim.Adam(params_to_optimize)

    # early stopping patience, how many epochs we want to wait after the
    # last time the validation loss improved before breaking the training loop
    patience = 3

    print("######## Train ResNet18 model ########")
    # Start the timer
    from timeit import default_timer as timer
    start_time = timer()

    # Train model_0
    resnnet18_model_results = engine.train(model=resnnet18_model, 
                                train_dataloader=train_dataloader,
                                test_dataloader=validation_dataloader,
                                optimizer=optimizer,
                                patience=patience,
                                loss_fn=loss_fn,
                                epochs=NUM_EPOCHS,
                                device=device)

    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")

    final_test_loss, final_test_acc = engine.test_step(model=resnnet18_model, 
                                                       dataloader=test_dataloader,
                                                       loss_fn=loss_fn,
                                                       device=device
    )
    print(f"Final Test Accuracy: {final_test_acc:.4f}")

    utils.plot_loss_curves(resnnet18_model_results, images_dir, 'resnnet18_model_loss_curve.png')

    # Confusion matrix for test set
    print("######## Evaluating model ########")
    evaluation.make_confusion_matrix(
        model=resnnet18_model,
        dataloader=test_dataloader,
        class_names=class_names,
        device=device,
        save_path=images_dir, 
        filename='resnnet18_model_evaluation_matrix.png'
    )

    print("######## Generate saliency maps ########")
    evaluation.generate_saliency_maps(resnnet18_model, test_dataloader, class_names, device, images_dir, 'resnnet18_model_vanilla_saliency.png')
    grad_target = resnnet18_model.layer4[-1].conv2
    evaluation.visualize_all_classes_gradcam_resnet18(resnnet18_model, test_dataloader, class_names, device, grad_target, images_dir, 'resnnet18_model_loss_gradcam_saliency.png')

    print("######## Check class features ########")
    evaluation.visualize_resnet_features(resnnet18_model, train_dataloader, class_names, resnnet18_model.conv1, 'Layer 0', device, images_dir, 'resnnet18_model_features_layer0.png') # layer 0
    evaluation.visualize_resnet_features(resnnet18_model, train_dataloader, class_names, resnnet18_model.layer3[-1], 'Layer 3', device, images_dir, 'resnnet18_model_features_layer3.png') # layer 3

    print("######## Saving ResNet18 model ########")
    utils.save_model(model=resnnet18_model,
                    target_dir="models",
                    model_name="resnnet18_model.pth")
    

def train_ResNet18_two_stage():
    # Setup hyperparameters for this model
    NUM_EPOCHS = 25
    BATCH_SIZE = 16
    # two learning rates for Layer-Specific Learning Rate
    BASE_LR = 0.00001  # very slow for pre-trained middle layers
    HEAD_LR = 0.0005   # faster for new 1-channel conv1 and fc head

    # Setup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create DataLoaders with help from data_setup.py
    print("######## Create DataLoaders ########")
    train_dataloader, test_dataloader, validation_dataloader, class_names, train_data = data_setup.create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        validation_dir=validation_dir,
        batch_size=BATCH_SIZE,
        info='ResNet18'
    )

    print("######## Check transformations on random images from train set ########")
    num_samples_to_show = 3
    original_image_paths, enhanced_image_tensors = \
    train_data._get_random_samples_for_display(num_samples=num_samples_to_show)
    print(f"\nFetched {len(original_image_paths)} random samples for display.")
    # Display the image pairs ---
    utils.display_image_pairs(original_image_paths, enhanced_image_tensors)

    # Create model
    print("######## Fetch ResNet18 model ########")
    resnnet18_model = model_builder.get_resnet18(output_shape=len(class_names), pretrained=True).to(device)
    print(resnnet18_model)

    print(f"Is conv1 trainable? {resnnet18_model.conv1.weight.requires_grad}")
    print(f"Is layer4 trainable? {resnnet18_model.layer4[0].conv1.weight.requires_grad}")

    for param in resnnet18_model.parameters():
        param.requires_grad = False

    for param in resnnet18_model.conv1.parameters():
        param.requires_grad = True
    for param in resnnet18_model.fc.parameters():
        param.requires_grad = True

    optimizer_stage1 = torch.optim.Adam([
        {'params': resnnet18_model.conv1.parameters(), 'lr': 0.001},
        {'params': resnnet18_model.fc.parameters(), 'lr': 0.001}
    ])

    # Setup loss function and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()

    print("######## Train ResNet18 model first stage ########")
    # Start the timer
    from timeit import default_timer as timer
    start_time = timer()

    # Train model_0
    resnnet18_model_results = engine.train(model=resnnet18_model, 
                                train_dataloader=train_dataloader,
                                test_dataloader=validation_dataloader,
                                optimizer=optimizer_stage1,
                                patience=2,
                                loss_fn=loss_fn,
                                epochs=5,
                                device=device)

    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")

    torch.save(resnnet18_model.state_dict(), "./models/resnnet18_stage1_best.pth")
    resnnet18_model.load_state_dict(torch.load("./models/resnnet18_stage1_best.pth"))

    for param in resnnet18_model.parameters():
        param.requires_grad = True

    # using a very low Learning Rate to avoid "shattering" pre-trained weights
    optimizer_stage2 = torch.optim.Adam([
        {'params': resnnet18_model.conv1.parameters(), 'lr': 0.0001},
        {'params': resnnet18_model.layer1.parameters(), 'lr': 0.00001},
        {'params': resnnet18_model.layer2.parameters(), 'lr': 0.00001},
        {'params': resnnet18_model.layer3.parameters(), 'lr': 0.00001},
        {'params': resnnet18_model.layer4.parameters(), 'lr': 0.00001},
        {'params': resnnet18_model.fc.parameters(),    'lr': 0.0001}
    ])

    print("######## Train ResNet18 model second stage ########")
    # Start the timer
    from timeit import default_timer as timer
    start_time = timer()

    # Train model_0
    resnnet18_model_results = engine.train(model=resnnet18_model, 
                                train_dataloader=train_dataloader,
                                test_dataloader=validation_dataloader,
                                optimizer=optimizer_stage2,
                                patience=5,
                                loss_fn=loss_fn,
                                epochs=15,
                                device=device)

    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")

    
    final_test_loss, final_test_acc = engine.test_step(model=resnnet18_model, 
                                                       dataloader=test_dataloader,
                                                       loss_fn=loss_fn,
                                                       device=device
    )
    print(f"Final Test Accuracy: {final_test_acc:.4f}")

    utils.plot_loss_curves(resnnet18_model_results, images_dir, 'resnnet18_model_loss_curve.png')

    # Confusion matrix for test set
    print("######## Evaluating model ########")
    evaluation.make_confusion_matrix(
        model=resnnet18_model,
        dataloader=test_dataloader,
        class_names=class_names,
        device=device,
        save_path=images_dir, 
        filename='resnnet18_model_evaluation_matrix.png'
    )

    print("######## Generate saliency maps ########")
    evaluation.generate_saliency_maps(resnnet18_model, test_dataloader, class_names, device, images_dir, 'resnnet18_model_two_stages_vanilla_saliency.png')
    grad_target = resnnet18_model.layer4[-1].conv2
    evaluation.visualize_all_classes_gradcam_resnet18(resnnet18_model, test_dataloader, class_names, device, grad_target, images_dir, 'resnnet18_model_two_stages_loss_gradcam_saliency.png')

    print("######## Check class features ########")
    evaluation.visualize_resnet_features(resnnet18_model, train_dataloader, class_names, resnnet18_model.conv1, 'Layer 0', device, images_dir, 'resnnet18_model_two_stages_features_layer0.png') # layer 0
    evaluation.visualize_resnet_features(resnnet18_model, train_dataloader, class_names, resnnet18_model.layer3[-1], 'Layer 3', device, images_dir, 'resnnet18_model_two_stages_features_layer3.png') # layer 3

    print("######## Saving ResNet18 model ########")
    utils.save_model(model=resnnet18_model,
                    target_dir="models",
                    model_name="resnnet18_model_two_stages.pth")


if __name__ == "__main__":

    utils.set_seed()
    #setup_dataset()

    #train_SimpleCNN()
    train_SimpleCNN128()
    #train_ResNet18()
    #train_ResNet18_two_stage()
    


