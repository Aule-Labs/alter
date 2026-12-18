const matrixOpacities = [
  0.34, 0.82, 0.53, 0.94, 0.42, 0.7, 0.31,
  0.68, 0.43, 0.9, 0.28, 0.75, 0.47, 0.96,
  0.52, 0.93, 0.36, 0.64, 0.87, 0.32, 0.71,
  0.91, 0.39, 0.74, 0.49, 0.95, 0.57, 0.3,
  0.45, 0.76, 0.33, 0.89, 0.55, 0.98, 0.4,
  0.84, 0.5, 0.92, 0.38, 0.67, 0.46, 0.79,
];

const inputYs = [114, 148, 182, 216, 250, 284];
const outputYs = [114, 148, 182, 216, 250, 284];

export function WeightMatrixIllustration() {
  return (
    <figure className="weight-figure">
      <figcaption className="weight-figure-heading">
        <span>Dense weight matrix · schematic</span>
      </figcaption>
      <svg className="weight-diagram" viewBox="0 0 560 305" role="img" aria-labelledby="weight-diagram-title weight-diagram-description">
        <title id="weight-diagram-title">Illustration of a dense model weight matrix</title>
        <desc id="weight-diagram-description">Input activations connect through a grid of weight parameters to output activations. The grid is illustrative, not loaded model data.</desc>

        <g className="weight-connections" aria-hidden="true">
          {inputYs.map((y, index) => (
            <path key={`input-${index}`} d={`M 87 ${y} C 124 ${y}, 145 ${111 + index * 34}, 184 ${111 + index * 34}`} />
          ))}
          {outputYs.map((y, index) => (
            <path key={`output-${index}`} d={`M 432 ${111 + index * 34} C 470 ${111 + index * 34}, 482 ${y}, 514 ${y}`} />
          ))}
        </g>

        <g className="weight-inputs" aria-hidden="true">
          {inputYs.map((y, index) => <circle key={`input-node-${index}`} cx="75" cy={y} r="6" />)}
        </g>

        <g className="weight-cells" aria-hidden="true">
          {matrixOpacities.map((opacity, index) => {
            const column = index % 7;
            const row = Math.floor(index / 7);
            return <rect key={index} x={190 + column * 34} y={101 + row * 34} width="25" height="25" rx="3" style={{ opacity }} />;
          })}
        </g>

        <g className="weight-outputs" aria-hidden="true">
          {outputYs.map((y, index) => <circle key={`output-node-${index}`} cx="526" cy={y} r="6" />)}
        </g>

      </svg>
      <div className="weight-diagram-labels">
        <span>Input</span>
        <span>Weights</span>
        <span>Output</span>
      </div>
    </figure>
  );
}
