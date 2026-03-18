import type { ObservationSample } from "../maze";

export function flattenObservation(observation: ObservationSample): Float32Array {
  const totalLength =
    observation.input.localTensor.length +
    observation.input.globalTensor.length +
    observation.input.scalarTensor.length;
  const flattened = new Float32Array(totalLength);
  let offset = 0;

  flattened.set(observation.input.localTensor, offset);
  offset += observation.input.localTensor.length;
  flattened.set(observation.input.globalTensor, offset);
  offset += observation.input.globalTensor.length;
  flattened.set(observation.input.scalarTensor, offset);

  return flattened;
}

export function getObservationVectorSize(observation: ObservationSample): number {
  return (
    observation.input.localTensor.length +
    observation.input.globalTensor.length +
    observation.input.scalarTensor.length
  );
}
