
clc;
clear;
close all;

% Read image
img = imread('test.jpg');

% Convert to grayscale
gray = rgb2gray(img);
gray_double = double(gray);

% 1. RGB Histogram
figure;

subplot(2,3,1);
imhist(img(:,:,1));
title('Red Histogram');

subplot(2,3,2);
imhist(img(:,:,2));
title('Green Histogram');

subplot(2,3,3);
imhist(img(:,:,3));
title('Blue Histogram');

% 2. Edge Detection
sobel = edge(gray,'sobel');
canny = edge(gray,'canny');

subplot(2,3,4);
imshow(sobel);
title('Sobel Edge Detection');

subplot(2,3,5);
imshow(canny);
title('Canny Edge Detection');

% 3. Statistical Analysis
mean_value = mean(gray_double(:));
std_value = std(gray_double(:));
variance_value = var(gray_double(:));

disp('Image Statistics');

disp(['Mean: ',num2str(mean_value)]);
disp(['Standard Deviation: ',num2str(std_value)]);
disp(['Variance: ',num2str(variance_value)]);

% 4. FFT Analysis
F = fft2(gray_double);
S = fftshift(F);
frequency = log(1+abs(S));

figure;
imshow(frequency,[]);
title('FFT Frequency Spectrum');

% 5. Noise Estimation
smooth = imgaussfilt(gray_double,1);
noise = gray_double - smooth;

noise_level = std(noise(:));

disp(['Noise Level: ',num2str(noise_level)]);

% 6. Image Quality Analysis
imwrite(img,'compressed.jpg','Quality',90);

compressed = imread('compressed.jpg');

mse_value = immse(img,compressed);
psnr_value = psnr(img,compressed);

disp(['MSE: ',num2str(mse_value)]);
disp(['PSNR: ',num2str(psnr_value)]);

% 7. Polynomial Curve Fitting
row_mean = mean(gray_double,2);

x = (1:length(row_mean))';

p = polyfit(x,row_mean,3);

fitted = polyval(p,x);

figure;

plot(x,row_mean,'b');
hold on;
plot(x,fitted,'r','LineWidth',2);

title('Polynomial Curve Fitting');
xlabel('Image Rows');
ylabel('Mean Intensity');

legend('Original','Fitted');
grid on;

disp('MATLAB Image Analysis Completed');
