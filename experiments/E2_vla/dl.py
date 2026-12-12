from huggingface_hub import snapshot_download
snapshot_download('THUSI-Lab/GameScaling-0.8B-S3', local_dir='model')
print('done')
