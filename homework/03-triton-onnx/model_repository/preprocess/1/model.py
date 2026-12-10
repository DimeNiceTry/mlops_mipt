import numpy as np
import triton_python_backend_utils as pb_utils

from preprocessing import prepare_image


class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            images = pb_utils.get_input_tensor_by_name(request, "IMAGE_B64").as_numpy()
            try:
                pixels = np.stack([prepare_image(encoded) for encoded in images[:, 0]])
            except (ValueError, OSError) as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(str(error), pb_utils.TritonError.INVALID_ARG)
                )
            else:
                response = pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("PIXELS", pixels)])
            responses.append(response)
        return responses
