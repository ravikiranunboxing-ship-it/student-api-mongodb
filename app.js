const express = require('express');
const mongoose = require('mongoose');
const app = express();
const PORT = 3000;

app.use(express.json());

// Use 127.0.0.1 instead of localhost — fixes many Mac/Node.js IPv6 issues
const mongoURI = 'mongodb://127.0.0.1:27017/studentdb?directConnection=true';

mongoose.connect(mongoURI, {
  serverSelectionTimeoutMS: 5000,   // fail faster if can't connect
})
  .then(() => console.log('✅ Connected to MongoDB at 127.0.0.1:27017'))
  .catch(err => {
    console.error('❌ MongoDB connection failed!');
    console.error('Error details:', err.message);
    console.error('Make sure MongoDB is running: brew services start mongodb-community');
    process.exit(1);   // stop app if DB is not available
  });

// Student Schema & Model
const studentSchema = new mongoose.Schema({
  name:   { type: String, required: true, trim: true },
  mobile: { type: String, required: true, trim: true }
});

const Student = mongoose.model('Student', studentSchema);

// ────────────────────────────────────────────────
// CRUD Routes
// ────────────────────────────────────────────────

// CREATE
app.post('/students', async (req, res) => {
  try {
    const { name, mobile } = req.body;
    if (!name || !mobile) {
      return res.status(400).json({ error: 'name and mobile are required' });
    }
    const student = new Student({ name, mobile });
    await student.save();
    res.status(201).json(student);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// READ ALL
app.get('/students', async (req, res) => {
  const students = await Student.find().lean();
  res.json(students);
});

// READ ONE
app.get('/students/:id', async (req, res) => {
  try {
    const student = await Student.findById(req.params.id);
    if (!student) return res.status(404).json({ error: 'Student not found' });
    res.json(student);
  } catch (err) {
    res.status(400).json({ error: 'Invalid ID format' });
  }
});

// UPDATE (partial)
app.put('/students/:id', async (req, res) => {
  try {
    const student = await Student.findByIdAndUpdate(
      req.params.id,
      { $set: req.body },     // only update fields that are sent
      { new: true, runValidators: true }
    );
    if (!student) return res.status(404).json({ error: 'Student not found' });
    res.json(student);
  } catch (err) {
    res.status(400).json({ error: err.message });
  }
});

// DELETE
app.delete('/students/:id', async (req, res) => {
  try {
    const student = await Student.findByIdAndDelete(req.params.id);
    if (!student) return res.status(404).json({ error: 'Student not found' });
    res.status(204).send();
  } catch (err) {
    res.status(400).json({ error: 'Invalid ID' });
  }
});

// Start server only if DB is connected
const server = app.listen(PORT, () => {
  console.log(`🚀 Server running → http://localhost:${PORT}`);
  console.log('Try: curl http://localhost:3000/students');
});

// Graceful shutdown (Ctrl+C)
process.on('SIGINT', () => {
  console.log('\nShutting down...');
  server.close(() => {
    mongoose.connection.close(false, () => {
      console.log('MongoDB connection closed.');
      process.exit(0);
    });
  });
});