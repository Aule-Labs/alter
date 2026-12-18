export type AlterBrowserErrorCode =
  | "MODEL_TOO_LARGE"
  | "MODEL_FORMAT_UNSUPPORTED"
  | "MODEL_ARCHITECTURE_UNSUPPORTED"
  | "MODEL_INVALID"
  | "TENSOR_INVALID"
  | "WEBGPU_UNAVAILABLE"
  | "MEMORY_BUDGET_EXCEEDED"
  | "GPU_DEVICE_LOST"
  | "EXPERIMENT_CANCELLED"
  | "OPERATION_TIMEOUT"
  | "INVALID_REQUEST"
  | "OPERATION_UNSUPPORTED";

export class AlterBrowserError extends Error {
  readonly code: AlterBrowserErrorCode;

  constructor(code: AlterBrowserErrorCode, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = "AlterBrowserError";
    this.code = code;
  }
}
