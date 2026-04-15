import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";

// 挂载应用根组件；StrictMode 仅用于开发阶段帮助发现潜在问题。
ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
