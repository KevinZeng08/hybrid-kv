import os 
import json
from transformers import AutoProcessor, AutoTokenizer, Qwen2VLForConditionalGeneration
from collections import defaultdict
from tqdm import tqdm
import torch
import re
from PIL import Image
import sys
from visual_head.llava_onevision_model import LlavaOnevisionForConditionalGeneration

head_counter = defaultdict(list)


#############  load model  #############
model_version = "llava-ov"
layer_num = 28
head_num = 28
pretrained = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    pretrained,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
image_counter = 0
processor = AutoProcessor.from_pretrained(pretrained)
config = model.config

#############  preprocess data  #############
def parse_ocr_data(ocr_data):
    pattern = re.compile(r'<ref>(.*?)</ref><quad>\((\d+),(\d+)\),\((\d+),(\d+)\)</quad>')

    parsed_pairs = []

    matches = pattern.findall(ocr_data)
    for match in matches:
        ref_content = match[0]
        quad_coords = ((int(match[1]), int(match[2])), (int(match[3]), int(match[4])))
        parsed_pairs.append((ref_content, quad_coords))

    return parsed_pairs

def parse_synthdog_data(data):
    parsed_pairs = []
    for da in data:
        content = da['chunk']
        coords = da['coord']
        quad_coords = ((coords[0][0], coords[0][1]), (coords[1][0], coords[1][1]))
        parsed_pairs.append((content, quad_coords))
    # print(parsed_pairs)
    return parsed_pairs

def find_image_idx(image_size, image_feature, parsed_data):
        '''
        image_size: (width, height)
        image_feature: (channel, height, width)
        parsed_data: [(content, bbox)]
        '''
        flag_idxs =  []
        origin_img_width, origin_img_height = image_size
        mapping_pixel_width, mapping_pixel_height = origin_img_width // image_feature.shape[2], origin_img_height // image_feature.shape[1]
        for parse_data in parsed_data:
            flag = torch.zeros(1, image_feature.shape[1], image_feature.shape[2]).to(image_feature.device)
            bbox = parse_data[1]
            bbox_width = (bbox[0][0], bbox[1][0])
            bbox_height = (bbox[0][1], bbox[1][1])
            start_width, end_width = bbox_width[0] // mapping_pixel_width, bbox_width[1] // mapping_pixel_width + 1
            start_height, end_height = bbox_height[0] // mapping_pixel_height, bbox_height[1] // mapping_pixel_height + 1
            flag[:, int(start_height):int(end_height), int(start_width):int(end_width)] = 1
            flag = torch.cat((flag, torch.zeros(1, flag.shape[1], 1).to(image_feature.device)), dim=-1) # image new line
            # import pdb; pdb.set_trace()
            flat_flag = flag.flatten(1,2)
            flag_idx = torch.where(flat_flag == 1)[1]
            flag_idxs.append((parse_data,flag_idx))
        return flag_idxs

def hit_score(attention_maxtrix, visual_head_score, inp, step_token, bbox_token_idx, topk=1):
    for layer_idx in range(layer_num):
        for head_idx in range(head_num):
            values, idx = attention_maxtrix[layer_idx][0][head_idx][-1].topk(topk)
            for v, i in zip(values, idx):
                if i in bbox_token_idx:
                    visual_head_score[layer_idx][head_idx][0] += 1/(len(bbox_token_idx))
                    visual_head_score[layer_idx][head_idx][1] += step_token
                    print(len(bbox_token_idx))
                    break

def decode(outputs, inp, ocr_idxs, prompt_len, max_decode_len):
    output, visual_head_score = [], [[[0, ''] for _ in range(head_num)] for _ in range(layer_num)]
    past_kv = outputs.past_key_values
    for step_i in range(max_decode_len):
        if step_i > 0:
            inp = inp.view(1, 1)
            outputs = model(input_ids=inp, past_key_values=past_kv, use_cache=True, output_attentions=True,)
        past_kv = outputs.past_key_values
        inp = outputs.logits[0, -1].argmax()
        # step_token = processor.convert_ids_to_tokens(inp.item())
        step_token = processor.decode(inp.item())
        output.append(inp.item())
        # import pdb; pdb.set_trace()

        if inp.item()==151645:  # end of sentence
            break

        count = 0
        hit_idx = 0
        for idx, meta_ocr in enumerate(ocr_idxs):
            if step_token in meta_ocr[0][0]:
                count += 1
                hit_idx = idx
        # import pdb; pdb.set_trace()
        if count == 1: # hit and only once in the OCR
            # print(step_token)
            # import pdb; pdb.set_trace()
            ocr_idx = ocr_idxs[hit_idx][1] + prompt_len
            hit_score(outputs.attentions, visual_head_score, inp, step_token, ocr_idx)
        else:
            continue

    return output, visual_head_score

def decode_qwen(outputs, ocr_idxs, prompt_len, max_decode_len):
    output, visual_head_score = [], [[[0, ''] for _ in range(head_num)] for _ in range(layer_num)]
    past_kv = outputs.past_key_values
    for step_i in range(max_decode_len):
        if step_i > 0:
            inp = inp.view(1, 1)
            outputs = model(input_ids=inp, past_key_values=past_kv, use_cache=True, output_attentions=True,)
        past_kv = outputs.past_key_values
        inp = outputs.logits[0, -1].argmax()
        # step_token = processor.convert_ids_to_tokens(inp.item())
        step_token = processor.decode(inp.item())
        output.append(inp.item())
        # import pdb; pdb.set_trace()

        if inp.item()==151645:  # end of sentence
            break

        count = 0
        hit_idx = 0
        for idx, meta_ocr in enumerate(ocr_idxs):
            if step_token in meta_ocr[0][0]:
                count += 1
                hit_idx = idx
        # import pdb; pdb.set_trace()
        if count == 1: # hit and only once in the OCR
            # print(step_token)
            # import pdb; pdb.set_trace()
            ocr_idx = ocr_idxs[hit_idx][1] + prompt_len
            hit_score(outputs.attentions, visual_head_score, inp, step_token, ocr_idx)
        else:
            continue

    return output, visual_head_score

def eval_single(idx, da):
    data_json = da
    image = Image.open(data_json['image_name']).convert("RGB")
    image_size = image.size

    parsed_data = parse_synthdog_data(data_json['2_coord'])
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    messages.append({"role": "user", "content": [
        {"type": "image", "image": f"{data_json['image_name']}"}, 
        {"type": "text", "text": "Provide all the OCR results of this image."}
        ]})
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=image, return_tensors='pt').to(0, model.dtype)

    inputs = inputs.to(model.device, model.dtype)

    if inputs["input_ids"].shape[1] >= 6000: # avoid OOM
        return
    global image_counter
    image_counter = image_counter + 1
    print(f"Processing {image_counter} images")
    
    with torch.no_grad():
        inputs['cache_position'] = torch.ones_like(inputs['input_ids'][0, :], dtype=torch.int64).cumsum(0) - 1
        prepare_var = model.prepare_inputs_for_generation(**inputs, use_cache=True)
        inputs.pop('cache_position') # here cache_position for transformers v4.46.2
        outputs = model(
            **inputs,
            use_cache=True,
            return_dict=True,
            output_attentions=True,
        )
        return_image_feature = outputs["image_hidden_states"]
        # import pdb;pdb.set_trace()

        ocr_idxs = find_image_idx(image_size, return_image_feature, parsed_data)
        # prompt_len = int(torch.where(inputs["input_ids"][0]<0)[0][0]) + 576 # base image
        prompt_len = int(torch.where(inputs['input_ids'][0]==151646)[0][0])
        output, visual_head_score = decode(outputs, inputs["input_ids"][:,-1], ocr_idxs, prompt_len, max_decode_len=1024)
        # response = processor.decode(output,skip_special_tokens=True).strip()
    
    for layer_idx in range(layer_num):
        for head_idx in range(head_num):
            head_counter[f"{layer_idx}-{head_idx}"].append(visual_head_score[layer_idx][head_idx][0])
    
    torch.cuda.empty_cache()



def main():
    data_path = "/home/zbw/huggingface/dataset/synthdog-en/synthdog-en.json"
    with open(data_path, 'r') as f:
        data = json.load(f)
    data = data

    for idx, da in enumerate(tqdm(data)):
        if image_counter >= 1000:
            break
        eval_single(idx, da)

    with open(f"./visual_head/head_score/{model_version}.json", 'w') as f:
        json.dump(head_counter, f)


if __name__ == "__main__":
    main()

