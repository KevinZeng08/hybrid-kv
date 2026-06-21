from workers.baseworker import *
import sys
from PIL import Image
import torch
import re
from .memory import *
set_memory_list()
######################## Multi-image application ########################

class Qwen2_5_VL(BaseWorker):
    def init_components(self, config):
        import os
        from transformers import AutoProcessor, AutoTokenizer
        
        # Check if we should use custom modeling
        method = getattr(config, 'method', 'full') or os.environ.get('METHOD', 'full')
        
        if method in ['hybridkv', 'hybridkv_cpu']:
            from hybridkv.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
        elif method in ['sparsemm', 'lookm', 'madakv', 'snapkv']:
            # Apply method-specific patches if needed
            from hybridkv.monkeypatch import replace_qwen
            replace_qwen(method)
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
        elif method == 'fullkv':
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
        else:
            raise NotImplementedError(f"Method {method} is not supported for Qwen2.5 VL model.")
        
        # Model loading arguments
        model_kwargs = {
            "torch_dtype": "auto",
            "device_map": "cuda",
        }
        
        # Add attention implementation if specified
        attn_implementation = getattr(config, 'attn_implementation', None)
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
            
        # Load model and processor
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_dir, **model_kwargs
        ).eval()
        
        self.processor = AutoProcessor.from_pretrained(
            config.model_dir, 
            max_pixels=getattr(config, 'max_pixels', 1605632),
            min_pixels=getattr(config, 'min_pixels', 256 * 28 * 28)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_dir)
        self.method = method
        self.system_prompt = getattr(config, 'system_prompt', "You are a helpful assistant.")
        
    def forward(self, questions, image_paths, device, gen_kwargs):
        import base64
        import re
        from io import BytesIO
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        
        answers = []
        for question, images_path in zip(questions, image_paths):
            # Prepare messages
            batched_messages = []
            message = [{"role": "system", "content": self.system_prompt}]
            
            # Process visual inputs
            processed_visuals = []
            for img_path in images_path:
                if isinstance(img_path, str):
                    if img_path.endswith((".mp4", ".MP4", ".avi", ".mov", ".mkv")):
                        # Video file
                        processed_visuals.append({
                            "type": "video", 
                            "video": img_path, 
                            "max_pixels": 1605632, 
                            "min_pixels": 256 * 28 * 28
                        })
                    else:
                        # Image file
                        img = Image.open(img_path).convert("RGB")
                        buffer = BytesIO()
                        img.save(buffer, format="JPEG")
                        base64_bytes = base64.b64encode(buffer.getvalue())
                        base64_string = base64_bytes.decode("utf-8")
                        processed_visuals.append({
                            "type": "image", 
                            "image": f"data:image/jpeg;base64,{base64_string}",
                            "max_pixels": 1605632,
                            "min_pixels": 256 * 28 * 28
                        })
            
            # Clean question and add to message
            question = question.replace('<ImageHere>', '').strip()
            message.append({
                "role": "user",
                "content": processed_visuals + [{"type": "text", "text": question}],
            })
            import os
            os.environ["QUESTION"] = question
            
            batched_messages.append(message)
            
            # Process inputs
            texts = [self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) 
                    for msg in batched_messages]
            image_inputs, video_inputs = process_vision_info(batched_messages)
            
            inputs = self.processor(
                text=texts, 
                images=image_inputs, 
                videos=video_inputs, 
                padding=True, 
                return_tensors="pt"
            )
            inputs = inputs.to(device)
            # print(f"Token Length: {inputs['input_ids'].shape[1]}")
            
            # Set default generation kwargs
            default_gen_kwargs = {
                "max_new_tokens": 128,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
                "do_sample": False,
            }
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}
            
            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None
            
            # Generate response
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                output_ids = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **current_gen_kwargs,
                    use_cache=True,
                )
            
            # Decode answer
            generated_ids_trimmed = [out_ids[len(in_ids):] 
                                   for in_ids, out_ids in zip(inputs.input_ids, output_ids)]
            answer = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0].strip()

            answers.append(answer)

        return answers


class Llava_OneVision(BaseWorker):
    def init_components(self, config):
        import os
        from transformers import AutoProcessor, AutoTokenizer

        # Check if we should use custom modeling
        method = getattr(config, 'method', 'full') or os.environ.get('METHOD', 'full')

        if method in ['hybridkv', 'hybridkv_cpu']:
            from hybridkv.modeling_llava_onevision import LlavaOnevisionForConditionalGeneration
        elif method in ['sparsemm', 'lookm', 'madakv', 'snapkv']:
            # Apply method-specific patches if needed
            from hybridkv.monkeypatch import replace_llava_onevision
            replace_llava_onevision(method)
            from transformers import LlavaOnevisionForConditionalGeneration
        elif method == 'fullkv':
            from transformers import LlavaOnevisionForConditionalGeneration
        else:
            raise NotImplementedError(f"Method {method} is not supported for LLaVA OneVision model.")

        # Model loading arguments
        model_kwargs = {
            "torch_dtype": "auto",
            "device_map": "cuda",
        }

        # Add attention implementation if specified
        attn_implementation = getattr(config, 'attn_implementation', None)
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            config.model_dir, **model_kwargs
        ).eval()
        self.processor = AutoProcessor.from_pretrained(config.model_dir)

        self.tokenizer = self.processor.tokenizer
        self.method = method
        self.tokenizer.padding_side = "left"

        # Set conversation template for LLaVA OneVision
        self.system_prompt = getattr(config, 'system_prompt', "You are a helpful assistant.")
    
    def forward(self, questions, image_paths, device, gen_kwargs):
        answers = []
        for question, images_path in zip(questions, image_paths):
            
            visuals = []
            task_type = "image"
            if images_path:
                if images_path[0].endswith((".mp4", ".MP4", ".avi", ".mov", ".mkv")):
                    task_type = "video"
                    visuals = [self.load_video(video_path, max_frames_num=32) for video_path in images_path]

                else:
                    visuals = [Image.open(img_path).convert("RGB") for img_path in images_path]
            
            # Prepare conversation
            # Determine the correct token based on the visual type
            if task_type == "video":
                # Assuming a placeholder for video, adjust if your model uses a different one
                image_tokens = "<video>" * len(visuals)
            else:
                image_tokens = "<image>" * len(visuals)

            # Prepend image tokens to the question if they're not already there
            # Clean question and add to message
            # import pdb;pdb.set_trace()
            question = question.replace('<ImageHere>', '').strip()
            # if "<image>" not in question and "<video>" not in question:
            #     context = f"{image_tokens}\n{question}"
            # else:
            #     context = question
            context = []
            for _ in range(len(images_path)):
                context.append({"type": task_type})
            context.append({"type": "text", "text": question})
            
            # Create the message structure for the chat template
            messages = [{"role": "user", "content": context}]

            # Apply the chat template to format the prompt
            # prompt = self.processor.tokenizer.apply_chat_template(
            #     messages,
            #     tokenize=False,
            #     add_generation_prompt=True
            # )
            prompt = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                )

            # Process inputs using LLaVA processor
            if task_type == "video":
                inputs = self.processor(text=prompt, videos=visuals, return_tensors="pt").to(device)
            else:
                inputs = self.processor(text=prompt, images=visuals, padding=True, return_tensors="pt").to(device)
            # print(f"Token Length: {inputs['input_ids'].shape[1]}")

            # Set default generation kwargs
            default_gen_kwargs = {
                "max_new_tokens": 128,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
                "do_sample": False,
            }
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}

            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            current_gen_kwargs.pop("temperature")
            
            # Generate response
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                output_ids = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **current_gen_kwargs,
                    use_cache=True,
                )

            # Decode answer
            input_token_len = inputs.input_ids.shape[1]
            generated_ids_trimmed = output_ids[:, input_token_len:]
            answer = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
            )[0].strip()

            answers.append(answer)

        return answers
