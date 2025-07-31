# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Callable, Mapping, Optional, Union

from torchtune.data import Message
from torchtune.datasets._packed import PackedDataset
from torchtune.datasets._sft import SFTDataset
from torchtune.modules.transforms import Transform


class StyleTransferToMessages(Transform):
    """
    Transform that converts preference data (chosen/rejected conversations) into instruct chat format
    for style transfer training.
    
    The output format is:
    - System: "You are doing style transfer. Transform the AI's response style from rejected to chosen."
    - User: "Human: [prompt]\nAI: [rejected_response]" 
    - Assistant: [chosen_response] (target)
    """
    SYSTEM_PROMPT = "You are an LLM for style transfer. Transform the AI's final message to be more conversational, emotionally intelligent, and well-written while preserving the core meaning and information. Only output your version of the final message and nothing else."

    
    def __init__(self, system_prompt: str = SYSTEM_PROMPT, train_on_input: bool = True):
        self.system_prompt = system_prompt
        self.train_on_input = train_on_input
    
    def __call__(self, sample: Mapping[str, Any]) -> Mapping[str, Any]:
        chosen_messages = sample["chosen"]
        rejected_messages = sample["rejected"]
        
        chosen_final_response = chosen_messages[-1]["content"]
        rejected_conversation = self._extract_conversation_and_final_response(rejected_messages)
        
        user_conversation = self._build_user_conversation(rejected_conversation)
        
        messages = [
            Message(role="system", content=self.system_prompt, masked=not self.train_on_input),
            Message(role="user", content=user_conversation, masked=not self.train_on_input),
            Message(role="assistant", content=chosen_final_response, masked=False)
        ]
        return {"messages": messages}
    
    def _extract_conversation_and_final_response(self, messages: list[dict]) -> tuple[list[tuple[str, str]], str]:
        """
        Extract conversation history and final response from a list of message dictionaries.
        Returns (conversation_history, final_response).
        """
        conversation = []        
        for i in range(len(messages) - 1):
            message = messages[i]
            next_message = messages[i + 1]
            
            if message["role"] == "user" and next_message["role"] == "assistant":
                conversation.append((message["content"], next_message["content"]))
        
        return conversation
    
    def _build_user_conversation(self, rejected_conversation: list[tuple[str, str]]) -> str:
        """
        Build the user conversation string in "Human: ...\nAI: ..." format.
        Uses the chosen conversation for context and rejected conversation for the final AI response.
        """
        conversation_parts = []
        
        # Add conversation history from rejected conversation
        for human_msg, ai_msg in rejected_conversation:
            conversation_parts.append(f"Human: {human_msg}")
            conversation_parts.append(f"AI: {ai_msg}")
        
        return "\n".join(conversation_parts)


class StyleTransferDataset(SFTDataset):
    """
    Dataset for style transfer training that converts preference data into instruct chat format.
    
    This dataset takes preference data (chosen/rejected conversations) and converts it to:
    - System: "You are doing style transfer. Transform the AI's response style from rejected to chosen."
    - User: "Human: [prompt]\nAI: [rejected_response]"
    - Assistant: [chosen_response] (target)
    
    Args:
        source (str): path to dataset repository on Hugging Face. For local datasets,
            define source as the data file type (e.g. "json", "csv", "text") and pass
            in the filepath in ``data_files``.
        tokenizer: Tokenizer used by the model that implements the ``tokenize_messages`` method.
        column_map (Optional[dict[str, str]]): mapping of column names. Default is None.
        system_prompt (str): system prompt for style transfer. Default is "You are doing style transfer. Transform the AI's response style from rejected to chosen."
        train_on_input (bool): Whether the model should be trained on the input prompt. Default is True.
        filter_fn (Optional[Callable]): callable used to filter the dataset prior to any pre-processing.
        packed (bool): Whether or not to pack the dataset to ``max_seq_len`` prior to training. Default is False.
        **load_dataset_kwargs (dict[str, Any]): additional keyword arguments to pass to ``load_dataset``.
    """
    
    def __init__(
        self,
        *,
        source: str,
        tokenizer,
        column_map: Optional[dict[str, str]] = None,
        system_prompt: str = StyleTransferToMessages.SYSTEM_PROMPT,
        train_on_input: bool = True,
        filter_fn: Optional[Callable] = None,
        packed: bool = False,
        **load_dataset_kwargs: dict[str, Any],
    ) -> None:
        # Extract packed parameter if present
        self.packed = load_dataset_kwargs.pop('packed', False)
        
        # Create the message transform for style transfer
        message_transform = StyleTransferToMessages(system_prompt=system_prompt, train_on_input=train_on_input)
        
        # Call parent constructor with our custom message transform and tokenizer
        super().__init__(
            source=source,
            message_transform=message_transform,
            model_transform=tokenizer,
            filter_fn=filter_fn,
            **load_dataset_kwargs,
        )
        
        # If packed is True, wrap with PackedDataset
        if self.packed:
            if tokenizer.max_seq_len is None:
                raise ValueError(
                    "PackedDataset requires a max_seq_len to be set on the tokenizer."
                )
            # Create a new PackedDataset wrapper
            packed_dataset = PackedDataset(self, max_seq_len=tokenizer.max_seq_len)
            # Replace our __getitem__ and __len__ methods with the packed dataset's
            self.__getitem__ = packed_dataset.__getitem__
            self.__len__ = packed_dataset.__len__
            # Store the packed dataset for reference
            self._packed_dataset = packed_dataset


def style_transfer_dataset(
    tokenizer,
    *,
    source: str,
    column_map: Optional[dict[str, str]] = None,
    system_prompt: str = StyleTransferToMessages.SYSTEM_PROMPT,
    train_on_input: bool = True,
    filter_fn: Optional[Callable] = None,
    packed: bool = False,
    **load_dataset_kwargs: dict[str, Any],
) -> Union[StyleTransferDataset, PackedDataset]:
    """
    Configure a style transfer dataset that converts preference data into instruct chat format.
    
    This builder function can be used to configure a style transfer dataset directly from the yaml config.
    
    Args:
        tokenizer: Tokenizer used by the model that implements the ``tokenize_messages`` method.
        source (str): path to dataset repository on Hugging Face. For local datasets,
            define source as the data file type (e.g. "json", "csv", "text"), pass
            in the filepath in ``data_files``.
        column_map (Optional[dict[str, str]]): mapping of column names. Default is None.
        system_prompt (str): system prompt for style transfer. Default is "You are doing style transfer. Transform the AI's response style from rejected to chosen."
        train_on_input (bool): Whether the model should be trained on the input prompt. Default is True.
        filter_fn (Optional[Callable]): callable used to filter the dataset prior to any pre-processing.
        packed (bool): Whether or not to pack the dataset to ``max_seq_len`` prior to training. Default is False.
        **load_dataset_kwargs (dict[str, Any]): additional keyword arguments to pass to ``load_dataset``.
    
    Returns:
        Union[StyleTransferDataset, PackedDataset]: the configured StyleTransferDataset or PackedDataset if packed=True
    """
    ds = StyleTransferDataset(
        source=source,
        tokenizer=tokenizer,
        column_map=column_map,
        system_prompt=system_prompt,
        train_on_input=train_on_input,
        filter_fn=filter_fn,
        packed=packed,
        **load_dataset_kwargs,
    )
    
    if packed:
        if tokenizer.max_seq_len is None:
            raise ValueError(
                "PackedDataset requires a max_seq_len to be set on the tokenizer."
            )
        return PackedDataset(ds, max_seq_len=tokenizer.max_seq_len)
    return ds 