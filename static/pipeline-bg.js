/*
 * Лёгкий анимированный фон «pipeline» для Route AI.
 *
 * Рисует на canvas сеть узлов и связей, имитирующую конвейер агента.
 * Уважает настройку prefers-reduced-motion и не мешает взаимодействию
 * (canvas имеет pointer-events: none через CSS-контейнер .pipeline-bg).
 */
(function () {
    "use strict";

    if (window.matchMedia &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        return;
    }

    var host = document.querySelector(".pipeline-bg");

    if (!host) {
        return;
    }

    var canvas = document.createElement("canvas");
    canvas.style.position = "absolute";
    canvas.style.inset = "0";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    host.appendChild(canvas);

    var context = canvas.getContext("2d");
    var nodes = [];
    var width = 0;
    var height = 0;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);

    function resize() {
        width = host.clientWidth || window.innerWidth;
        height = host.clientHeight || window.innerHeight;
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        context.setTransform(dpr, 0, 0, dpr, 0, 0);
        createNodes();
    }

    function createNodes() {
        var count = Math.max(18, Math.round((width * height) / 90000));
        nodes = [];

        for (var i = 0; i < count; i += 1) {
            nodes.push({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.35,
                vy: (Math.random() - 0.5) * 0.35,
                r: Math.random() * 1.8 + 1.2
            });
        }
    }

    function draw() {
        context.clearRect(0, 0, width, height);

        for (var i = 0; i < nodes.length; i += 1) {
            var a = nodes[i];

            a.x += a.vx;
            a.y += a.vy;

            if (a.x < 0 || a.x > width) a.vx *= -1;
            if (a.y < 0 || a.y > height) a.vy *= -1;

            for (var j = i + 1; j < nodes.length; j += 1) {
                var b = nodes[j];
                var dx = a.x - b.x;
                var dy = a.y - b.y;
                var distance = Math.sqrt(dx * dx + dy * dy);

                if (distance < 150) {
                    var alpha = (1 - distance / 150) * 0.18;
                    context.strokeStyle = "rgba(110, 150, 255, " + alpha + ")";
                    context.lineWidth = 1;
                    context.beginPath();
                    context.moveTo(a.x, a.y);
                    context.lineTo(b.x, b.y);
                    context.stroke();
                }
            }

            context.fillStyle = "rgba(150, 180, 255, 0.5)";
            context.beginPath();
            context.arc(a.x, a.y, a.r, 0, Math.PI * 2);
            context.fill();
        }

        window.requestAnimationFrame(draw);
    }

    window.addEventListener("resize", resize);
    resize();
    draw();
})();
