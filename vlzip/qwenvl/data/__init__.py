import re

VEGA_4k = {
    "annotation_path": "/path/to/VEGA/zhourax977/VEGA/datas/converted/IITC_4k_train_qas_valid.jsonl",
    "data_path": "/path/to/VEGA/zhourax977/VEGA/imgs",
}

llava_ov_single_image_all = {
    "annotation_path": "/path/to/jsons/llava-ov-single_image-all_valid.jsonl",
    "data_path": "/path/to/LLaVA-OneVision-Images",
}

llava_ov_ov_single_image_all = {
    "annotation_path": "/path/to/jsons/llava-ov-ov-single_image-all_valid.jsonl",
    "data_path": "/path/to/LLaVA-OneVision-Images",
}

llava_ov_ov_multi_image = {
    "annotation_path": "/path/to/M4-instruct-Json/m4_instruct_annotations_filtered2_valid.jsonl",
    "data_path": "",
}

llava_ov_ov_text = {
    "annotation_path": "/path/to/jsons/llava-ov-ov-text-all.jsonl",
    "data_path": "",
}

chatqa_reconstruction = {
    "annotation_path": "/path/to/jsons/chatqa_reconstruction-all.jsonl",
    "data_path": "",
}

long_text = {
    "annotation_path": "/path/to/jsons/long-text.jsonl",
    "data_path": "",
}

data_dict = {
    "VEGA_4k": VEGA_4k,
    "llava_ov_single_image_all": llava_ov_single_image_all,
    "llava_ov_ov_single_image_all": llava_ov_ov_single_image_all,
    "llava_ov_ov_multi_image": llava_ov_ov_multi_image,
    "llava_ov_ov_text": llava_ov_ov_text,
    "chatqa_reconstruction": chatqa_reconstruction,
    "long_text": long_text,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list
