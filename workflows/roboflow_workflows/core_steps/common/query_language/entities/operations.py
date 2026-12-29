from typing import Any, ClassVar, Dict, List, Literal, Union

from pydantic import BaseModel, ConfigDict, Field
from roboflow_workflows.core_steps.common.query_language.entities.enums import (
    ActionRecognitionPredictionProperty,
    ActionRecognitionProperty,
    ClassificationProperty,
    DetectionsProperty,
    DetectionsSelectionMode,
    DetectionsSortProperties,
    FrameMetadataProperty,
    ImageProperty,
    NumberCastingMode,
    SequenceAggregationFunction,
    SequenceAggregationMode,
    StatementsGroupsOperator,
)
from roboflow_workflows.execution_engine.entities.types import (
    ACTION_RECOGNITION_PREDICTION_KIND,
    ACTION_RECOGNITION_RESULT_KIND,
    BOOLEAN_KIND,
    BYTES_KIND,
    CLASSIFICATION_PREDICTION_KIND,
    DETECTION_KIND,
    DICTIONARY_KIND,
    FLOAT_KIND,
    FLOAT_ZERO_TO_ONE_KIND,
    IMAGE_KIND,
    INSTANCE_SEGMENTATION_PREDICTION_KIND,
    INTEGER_KIND,
    KEYPOINT_DETECTION_PREDICTION_KIND,
    LIST_OF_VALUES_KIND,
    OBJECT_DETECTION_PREDICTION_KIND,
    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
    STRING_KIND,
    TIMESTAMP_KIND,
    WILDCARD_KIND,
    ZONE_KIND,
)
from typing_extensions import Annotated

TYPE_PARAMETER_NAME = "type"
DEFAULT_OPERAND_NAME = "_"


class OperationDefinition(BaseModel):
    """Define a query operation.

    Set ``stop_chain_on_none_result`` to end the current chain on a ``None`` result.
    """

    stop_chain_on_none_result: ClassVar[bool] = False
    type: str


class StringToLowerCase(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Executes lowercase operation on input string",
            "compound": False,
            "input_kind": [STRING_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["StringToLowerCase"]


class StringToUpperCase(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Executes uppercase operation on input string",
            "compound": False,
            "input_kind": [STRING_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["StringToUpperCase"]


class LookupTable(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Changes value according to mapping stated in lookup table",
            "compound": False,
            "input_kind": [WILDCARD_KIND],
            "output_kind": [WILDCARD_KIND],
        },
    )
    type: Literal["LookupTable"]
    lookup_table: dict


class ToNumber(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Changes value into number - float or int depending on configuration",
            "compound": False,
            "input_kind": [
                STRING_KIND,
                BOOLEAN_KIND,
                INTEGER_KIND,
                FLOAT_KIND,
                FLOAT_ZERO_TO_ONE_KIND,
            ],
            "output_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["ToNumber"]
    cast_to: NumberCastingMode


class NumberRound(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Rounds the number",
            "compound": False,
            "input_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            "output_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["NumberRound"]
    decimal_digits: int


class SequenceMap(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Changes each value of sequence according to mapping stated in lookup table",
            "compound": True,
            "input_kind": [LIST_OF_VALUES_KIND],
            "output_kind": [LIST_OF_VALUES_KIND],
            "nested_operation_input_kind": [WILDCARD_KIND],
            "nested_operation_output_kind": [WILDCARD_KIND],
        },
    )
    type: Literal["SequenceMap"]
    lookup_table: dict


class NumericSequenceAggregate(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Aggregates numeric sequence using aggregation function like min or max - adjusted to work on numbers",
            "compound": False,
            "input_kind": [LIST_OF_VALUES_KIND],
            "output_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["NumericSequenceAggregate"]
    function: SequenceAggregationFunction
    neutral_value: Any = Field(default=None)


class SequenceAggregate(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Aggregates sequence using generic aggregation methods - adjusted to majority data types",
            "compound": False,
            "input_kind": [LIST_OF_VALUES_KIND],
            "output_kind": [WILDCARD_KIND],
        },
    )
    type: Literal["SequenceAggregate"]
    mode: SequenceAggregationMode


class ToString(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Stringifies data",
            "compound": False,
            "input_kind": [WILDCARD_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["ToString"]


class ToBoolean(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Changes input data into boolean",
            "compound": False,
            "input_kind": [FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND, INTEGER_KIND],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["ToBoolean"]


class StringSubSequence(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Takes sub-string of the input string",
            "compound": False,
            "input_kind": [STRING_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["StringSubSequence"]
    start: int = Field(default=0)
    end: int = Field(default=-1)


class DetectionsPropertyExtract(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Extracts property from detections-based prediction"
            "(as a list of elements - one element represents single detection)",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [LIST_OF_VALUES_KIND],
        },
    )
    type: Literal["DetectionsPropertyExtract"]
    property_name: DetectionsProperty


class DetectionsToDictionary(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Converts detections into `inference` response format dictionary",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [DICTIONARY_KIND],
        },
    )
    type: Literal["DetectionsToDictionary"]


class ActionRecognitionPropertyExtract(OperationDefinition):
    stop_chain_on_none_result: ClassVar[bool] = True
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Read a field from an Action Recognition Model result.",
            "compound": False,
            "input_kind": [ACTION_RECOGNITION_RESULT_KIND],
            "output_kind": [
                ACTION_RECOGNITION_PREDICTION_KIND,
                LIST_OF_VALUES_KIND,
                INTEGER_KIND,
                STRING_KIND,
            ],
            "output_kind_by_property": {
                ActionRecognitionProperty.TIMELINE.value: [
                    ACTION_RECOGNITION_PREDICTION_KIND.name,
                    LIST_OF_VALUES_KIND.name,
                ],
                ActionRecognitionProperty.ANALYZED_FROM_FRAME.value: [
                    INTEGER_KIND.name
                ],
                ActionRecognitionProperty.ANALYZED_UNTIL_FRAME.value: [
                    INTEGER_KIND.name
                ],
                ActionRecognitionProperty.ERROR_STATUS.value: [STRING_KIND.name],
            },
        },
    )
    type: Literal["ActionRecognitionPropertyExtract"]
    property_name: ActionRecognitionProperty = Field(
        description=(
            "Result field to return. Before the first successful window, extracting "
            "a frame bound returns null and skips the remaining operations in the chain."
        )
    )


class ActionRecognitionPredictionsPropertyExtract(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Read one field from each entry of a list of action "
            "ranges, such as an Action Recognition Model timeline or its new or "
            "completed actions. Returns one value per range, in list order.",
            "compound": False,
            "input_kind": [ACTION_RECOGNITION_PREDICTION_KIND],
            "output_kind": [LIST_OF_VALUES_KIND],
        },
    )
    type: Literal["ActionRecognitionPredictionsPropertyExtract"]
    property_name: ActionRecognitionPredictionProperty = Field(
        description=(
            "Range field to return. confidence is null for a range from an "
            "unscored model."
        )
    )


class ActionRecognitionPredictionsToDictionaries(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Convert action ranges to a list of dictionaries for "
            "JSON payloads. Each range uses the class key and includes confidence "
            "only when the model provides a score.",
            "compound": False,
            "input_kind": [ACTION_RECOGNITION_PREDICTION_KIND],
            "output_kind": [LIST_OF_VALUES_KIND],
        },
    )
    type: Literal["ActionRecognitionPredictionsToDictionaries"]


class ClassificationPropertyExtract(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Extracts property from detections-based prediction"
            "(as a list of elements - one element represents single detection)",
            "compound": False,
            "input_kind": [
                CLASSIFICATION_PREDICTION_KIND,
            ],
            "output_kind": [STRING_KIND, LIST_OF_VALUES_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["ClassificationPropertyExtract"]
    property_name: ClassificationProperty


class DetectionsSelection(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Selects bounding boxes based on predefined criterias",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
        },
    )
    type: Literal["DetectionsSelection"]
    mode: DetectionsSelectionMode


class ExtractDetectionProperty(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Extracts property from single detection",
            "compound": False,
            "input_kind": [DETECTION_KIND],
            "output_kind": [WILDCARD_KIND],
        },
    )
    type: Literal["ExtractDetectionProperty"]
    property_name: DetectionsProperty


class DetectionsFilter(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Filters out unwanted elements from detections-based prediction by "
            "applying filter operation in context of every single detection within prediction",
            "compound": True,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "nested_operation_input_kind": [DETECTION_KIND],
            "nested_operation_output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["DetectionsFilter"]
    filter_operation: "StatementGroup"


class SortDetections(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Changes the order of detected bounding boxes.",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
        },
    )
    type: Literal["SortDetections"]
    mode: DetectionsSortProperties
    ascending: bool = Field(default=True)


class DetectionsOffset(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Makes detected bounding boxes bigger by applying offset to its size",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
        },
    )
    type: Literal["DetectionsOffset"]
    offset_x: int
    offset_y: int


class DetectionsShift(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Shifting detected bounding boxes in assigned direction",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
        },
    )
    type: Literal["DetectionsShift"]
    shift_x: int
    shift_y: int


class RandomNumber(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Special operation to let random sampling - ignoring input data and changing it "
            "into random floating point value. To be used mainly to sample predictions or images.",
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
                WILDCARD_KIND,
            ],
            "output_kind": [FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["RandomNumber"]
    min_value: float = Field(default=0.0)
    max_value: float = Field(default=1.0)


class ExtractImageProperty(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Extracts specific property of image (like size)",
            "input_kind": [IMAGE_KIND],
            "output_kind": [INTEGER_KIND],
        },
    )
    type: Literal["ExtractImageProperty"]
    property_name: ImageProperty


class ExtractFrameMetadata(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Extracts specific property of frame (frame number, timestamp)",
            "input_kind": [IMAGE_KIND],
            "output_kind": [INTEGER_KIND, FLOAT_KIND, TIMESTAMP_KIND],
        },
    )
    type: Literal["ExtractFrameMetadata"]
    property_name: FrameMetadataProperty


class TimestampToISOFormat(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Serializes timestamp to ISO format.",
            "input_kind": [TIMESTAMP_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["TimestampToISOFormat"]


class ConvertImageToJPEG(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Converts image to JPEG",
            "input_kind": [IMAGE_KIND],
            "output_kind": [BYTES_KIND],
        },
    )
    type: Literal["ConvertImageToJPEG"]
    compression_level: int = Field(default=95, le=100, ge=1)


class ConvertDictionaryToJSON(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Converts dictionary to serialized JSON",
            "input_kind": [DICTIONARY_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["ConvertDictionaryToJSON"]


class ConvertImageToBase64(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Converts image to base64-encoded JPEG",
            "input_kind": [IMAGE_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["ConvertImageToBase64"]


class StringMatches(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if string matches regex",
            "compound": False,
            "input_kind": [STRING_KIND],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["StringMatches"]
    regex: str


class SequenceLength(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Operation determines the length of input sequence",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
                LIST_OF_VALUES_KIND,
                DICTIONARY_KIND,
            ],
            "output_kind": [INTEGER_KIND],
        },
    )
    type: Literal["SequenceLength"]


class SequenceElementsCount(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Operation counts unique elements of input sequence",
            "compound": False,
            "input_kind": [
                LIST_OF_VALUES_KIND,
            ],
            "output_kind": [DICTIONARY_KIND],
        },
    )
    type: Literal["SequenceElementsCount"]


class SequenceJoin(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Operation joins elements of input sequence into single string, "
            "placing separator between consecutive elements",
            "compound": False,
            "input_kind": [LIST_OF_VALUES_KIND],
            "output_kind": [STRING_KIND],
        },
    )
    type: Literal["SequenceJoin"]
    separator: str = ", "


class SequenceApply(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Operation applies chain of operations at every element of sequence",
            "compound": True,
            "input_kind": [LIST_OF_VALUES_KIND],
            "output_kind": [LIST_OF_VALUES_KIND],
            "nested_operation_input_kind": [WILDCARD_KIND],
            "nested_operation_output_kind": [WILDCARD_KIND],
        },
    )
    type: Literal["SequenceApply"]
    operations: List["AllOperationsType"]


class Multiply(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Multiplication",
            "compound": False,
            "input_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            "output_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["Multiply"]
    other: Union[int, float]


class Divide(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Dividing value against other",
            "compound": False,
            "input_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            "output_kind": [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
        },
    )
    type: Literal["Divide"]
    other: Union[int, float]


class DetectionsRename(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Renames classes in detections based on provided mapping",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
        },
    )
    type: Literal["DetectionsRename"]
    class_map: Union[Dict[str, str], str] = Field(
        description="Dictionary with classes replacement mapping or name of "
        "parameter delivering the mapping"
    )
    strict: Union[bool, str] = Field(
        description="Flag to decide if all class must be declared in `class_map` or name of parameter delivering "
        "the mapping. When set `True` all detections classes must be declared, otherwise error is raised.",
        default=True,
    )
    new_classes_id_offset: int = Field(
        description="When `strict` is `False`, this value determines the first "
        "index given to re-mapped classes. This value let user create new class ids which"
        "will not overlap with original identifiers.",
        default=1024,
    )


class PickDetectionsByParentClass(OperationDefinition):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Picks only those detections which are located inside "
            "parent detections of specific class",
            "compound": False,
            "input_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
            "output_kind": [
                OBJECT_DETECTION_PREDICTION_KIND,
                ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                INSTANCE_SEGMENTATION_PREDICTION_KIND,
                KEYPOINT_DETECTION_PREDICTION_KIND,
            ],
        },
    )
    type: Literal["PickDetectionsByParentClass"]
    parent_class: str = Field(description="Class of parent detections")


AllOperationsType = Annotated[
    Union[
        StringToLowerCase,
        StringToUpperCase,
        LookupTable,
        ToNumber,
        NumberRound,
        SequenceMap,
        SequenceApply,
        NumericSequenceAggregate,
        ToString,
        ToBoolean,
        StringSubSequence,
        DetectionsPropertyExtract,
        SequenceAggregate,
        ExtractDetectionProperty,
        DetectionsFilter,
        DetectionsOffset,
        DetectionsShift,
        DetectionsRename,
        RandomNumber,
        StringMatches,
        ExtractImageProperty,
        ExtractFrameMetadata,
        SequenceLength,
        SequenceElementsCount,
        SequenceJoin,
        Multiply,
        Divide,
        DetectionsSelection,
        SortDetections,
        ActionRecognitionPropertyExtract,
        ActionRecognitionPredictionsPropertyExtract,
        ActionRecognitionPredictionsToDictionaries,
        ClassificationPropertyExtract,
        ConvertImageToJPEG,
        ConvertImageToBase64,
        DetectionsToDictionary,
        ConvertDictionaryToJSON,
        PickDetectionsByParentClass,
        TimestampToISOFormat,
    ],
    Field(discriminator="type"),
]


class OperationsChain(BaseModel):
    operations: List[AllOperationsType]


class BinaryOperator(BaseModel):
    type: str


class Equals(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if two values given are equal",
            "operands_number": 2,
            "operands_kinds": [
                [
                    INTEGER_KIND,
                    STRING_KIND,
                    FLOAT_KIND,
                    FLOAT_ZERO_TO_ONE_KIND,
                    BOOLEAN_KIND,
                    LIST_OF_VALUES_KIND,
                ],
                [
                    INTEGER_KIND,
                    STRING_KIND,
                    FLOAT_KIND,
                    FLOAT_ZERO_TO_ONE_KIND,
                    BOOLEAN_KIND,
                    LIST_OF_VALUES_KIND,
                ],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) ==", "=="]


class NotEquals(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if two values given are not equal",
            "operands_number": 2,
            "operands_kinds": [
                [
                    INTEGER_KIND,
                    STRING_KIND,
                    FLOAT_KIND,
                    FLOAT_ZERO_TO_ONE_KIND,
                    BOOLEAN_KIND,
                    LIST_OF_VALUES_KIND,
                ],
                [
                    INTEGER_KIND,
                    STRING_KIND,
                    FLOAT_KIND,
                    FLOAT_ZERO_TO_ONE_KIND,
                    BOOLEAN_KIND,
                    LIST_OF_VALUES_KIND,
                ],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) !=", "!="]


class NumberGreater(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if first value (number) is greater than the second value (number)",
            "operands_number": 2,
            "operands_kinds": [
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) >"]


class NumberGreaterEqual(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if first value (number) is greater or equal than the second value (number)",
            "operands_number": 2,
            "operands_kinds": [
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) >="]


class NumberLower(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if first value (number) is lower than the second value (number)",
            "operands_number": 2,
            "operands_kinds": [
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) <"]


class NumberLowerEqual(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if first value (number) is lower or equal than the second value (number)",
            "operands_number": 2,
            "operands_kinds": [
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) <="]


class NumberInRange(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if first value (number) is within the inclusive range given as second value (list of two numbers: [min, max])",
            "operands_number": 2,
            "operands_kinds": [
                [INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
                [LIST_OF_VALUES_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Number) in range"]


class StringStartsWith(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if string given as first value starts with string provided as second value",
            "operands_number": 2,
            "operands_kinds": [
                [STRING_KIND],
                [STRING_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(String) startsWith"]


class StringEndsWith(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if string given as first value ends with string provided as second value",
            "operands_number": 2,
            "operands_kinds": [
                [STRING_KIND],
                [STRING_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(String) endsWith"]


class StringContains(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if string given as first value contains string provided as second value",
            "operands_number": 2,
            "operands_kinds": [
                [STRING_KIND],
                [STRING_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(String) contains"]


class In(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if first value is element of second value (usually list or dictionary)",
            "operands_number": 2,
            "operands_kinds": [
                [STRING_KIND, INTEGER_KIND, FLOAT_KIND, FLOAT_ZERO_TO_ONE_KIND],
                [LIST_OF_VALUES_KIND, DICTIONARY_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["in (Sequence)"]


class AllInSequence(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if all elements of first value are elements of second value (usually list)",
            "operands_number": 2,
            "operands_kinds": [
                [LIST_OF_VALUES_KIND],
                [LIST_OF_VALUES_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["all in (Sequence)"]


class AnyInSequence(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if any element of first value is element of second value (usually list)",
            "operands_number": 2,
            "operands_kinds": [
                [LIST_OF_VALUES_KIND],
                [LIST_OF_VALUES_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["any in (Sequence)"]


class UnaryOperator(BaseModel):
    type: str


class Exists(UnaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if value is given (not `None`)",
            "operands_number": 1,
            "operands_kinds": [
                [WILDCARD_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["Exists"]


class DoesNotExist(UnaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if value is not given (`None`)",
            "operands_number": 1,
            "operands_kinds": [
                [WILDCARD_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["DoesNotExist"]


class IsTrue(UnaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if value is `True`",
            "operands_number": 1,
            "operands_kinds": [
                [BOOLEAN_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Boolean) is True"]


class IsFalse(UnaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if value is `False`",
            "operands_number": 1,
            "operands_kinds": [
                [BOOLEAN_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Boolean) is False"]


class IsEmpty(UnaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if sequence is empty",
            "operands_number": 1,
            "operands_kinds": [
                [
                    LIST_OF_VALUES_KIND,
                    DICTIONARY_KIND,
                    OBJECT_DETECTION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                    INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    KEYPOINT_DETECTION_PREDICTION_KIND,
                ],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Sequence) is empty"]


class IsNotEmpty(UnaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if sequence is not empty",
            "operands_number": 1,
            "operands_kinds": [
                [
                    LIST_OF_VALUES_KIND,
                    DICTIONARY_KIND,
                    OBJECT_DETECTION_PREDICTION_KIND,
                    ORIENTED_OBJECT_DETECTION_PREDICTION_KIND,
                    INSTANCE_SEGMENTATION_PREDICTION_KIND,
                    KEYPOINT_DETECTION_PREDICTION_KIND,
                ],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Sequence) is not empty"]


class DetectionInZone(BinaryOperator):
    model_config = ConfigDict(
        json_schema_extra={
            "description": "Checks if detection is in zone",
            "operands_number": 2,
            "operands_kinds": [
                [DETECTION_KIND, ZONE_KIND],
            ],
            "output_kind": [BOOLEAN_KIND],
        },
    )
    type: Literal["(Detection) in zone"]


class StaticOperand(BaseModel):
    type: Literal["StaticOperand"]
    value: Any
    operations: List["AllOperationsType"] = Field(default_factory=list)


class DynamicOperand(BaseModel):
    type: Literal["DynamicOperand"]
    operations: List["AllOperationsType"] = Field(default_factory=list)
    operand_name: str = DEFAULT_OPERAND_NAME


class BinaryStatement(BaseModel):
    type: Literal["BinaryStatement"]
    left_operand: Annotated[
        Union[StaticOperand, DynamicOperand], Field(discriminator="type")
    ]
    comparator: Annotated[
        Union[
            In,
            AllInSequence,
            AnyInSequence,
            StringContains,
            StringEndsWith,
            StringStartsWith,
            NumberInRange,
            NumberLowerEqual,
            NumberLower,
            NumberGreaterEqual,
            NumberGreater,
            NotEquals,
            Equals,
            DetectionInZone,
        ],
        Field(discriminator="type"),
    ]
    right_operand: Annotated[
        Union[StaticOperand, DynamicOperand], Field(discriminator="type")
    ]
    negate: bool = False


class UnaryStatement(BaseModel):
    type: Literal["UnaryStatement"]
    operand: Annotated[
        Union[StaticOperand, DynamicOperand], Field(discriminator="type")
    ]
    operator: Annotated[
        Union[Exists, DoesNotExist, IsTrue, IsFalse, IsEmpty, IsNotEmpty],
        Field(discriminator="type"),
    ]
    negate: bool = False


class StatementGroup(BaseModel):
    type: Literal["StatementGroup"]
    statements: List[
        Annotated[
            Union[BinaryStatement, UnaryStatement, "StatementGroup"],
            Field(discriminator="type"),
        ]
    ] = Field(min_items=1)
    operator: StatementsGroupsOperator = StatementsGroupsOperator.OR


# DetectionsFilter, SequenceApply, StaticOperand and DynamicOperand name types that are
# defined later in this module, and the other three models embed them. pydantic would
# build these schemas on first use, and that build is not thread-safe: two threads that
# validate or describe at the same time on a new server can see a half-built class.
# Build them here, while the import lock is held.
for _model in (
    DetectionsFilter,
    SequenceApply,
    OperationsChain,
    StaticOperand,
    DynamicOperand,
    BinaryStatement,
    UnaryStatement,
):
    _model.model_rebuild()
del _model
