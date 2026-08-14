export const fetchMetrics = async () => {
  try {
    const response = await fetch("http://localhost:8000/api/metrics");
    if (!response.ok) throw new Error("Network response was not ok");
    return await response.json();
  } catch (error) {
    console.error("Error fetching metrics:", error);
    return null;
  }
};

export const predictScan = async (file, model = "federated_augmented") => {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model", model);

  try {
    const response = await fetch("http://localhost:8000/api/predict", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.detail || "Prediction failed");
    }
    return await response.json();
  } catch (error) {
    console.error("Error predicting scan:", error);
    throw error;
  }
};
